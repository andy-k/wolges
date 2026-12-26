// Copyright (C) 2020-2026 Andy Kurnia.

// a position as one CGP line: the board's rows top to bottom, a / between
// them, each its tiles (a blank in lowercase) and a number for each run of
// empty squares; the racks, the side to move's first, a / between them (? for
// a blank, and a rack known in part or not at all holding only what is known);
// the scores in the same order; the scoreless turns in a row; then operations,
// each a dash, its name, and its operands, or in the older form its name, its
// operands, and a semicolon. A move written in one (the last move, lm) is a
// coordinate and the word, the tiles played through in parentheses, joined by
// a dot; ex. and its tiles or how many, pass, or phony. and a placement
// challenged off

use super::{alphabet, board_layout, display, error, matrix, notation};

// a position read: the board's tiles, row by row, each player's rack and
// score, the side to move's first, the scoreless turns in a row, and each
// operation as its name (lowercase) and its operands, in the order written
pub struct Cgp {
    pub board: Vec<u8>,
    pub racks: Vec<Vec<u8>>,
    pub scores: Vec<i32>,
    pub zero_turns: u16,
    pub ops: Vec<(String, Vec<String>)>,
}

// a placement as a move writes it: where its word starts, and each tile of its
// word with whether it was on the board already (played through)
pub struct Place {
    pub down: bool,
    pub lane: i8,
    pub idx: i8,
    pub tiles: Vec<(u8, bool)>,
}

// a move as written: a placement, an exchange of tiles known, an exchange of
// so many tiles no one saw, a pass, or a placement challenged off
pub enum Move {
    Place(Place),
    Exchange(Vec<u8>),
    Hidden(usize),
    Pass,
    Phony(Place),
}

impl Place {
    // its word as a play holds one: 0 for a tile played through
    pub fn word(&self) -> Vec<u8> {
        (self.tiles.iter())
            .map(|&(tile, through)| if through { 0 } else { tile })
            .collect()
    }

    // each square its word covers, on a board of dim, and the tile there
    fn squares(&self, dim: &matrix::Dim) -> error::Returns<Vec<(usize, u8, bool)>> {
        let mut squares = Vec::with_capacity(self.tiles.len());
        for (i, &(tile, through)) in (0..=i8::MAX).zip(&self.tiles) {
            let (row, col) = match self.down {
                true => (self.idx.checked_add(i), Some(self.lane)),
                false => (Some(self.lane), self.idx.checked_add(i)),
            };
            match (row, col) {
                (Some(row), Some(col)) if row < dim.rows && col < dim.cols => {
                    squares.push((dim.at_on_board(row, col), tile, through));
                }
                _ => return Err("the word runs off the board".into()),
            }
        }
        Ok(squares)
    }

    // the board before it, from the board after it: each tile it placed taken
    // off, each checked to be there, as is each tile it played through
    pub fn take_off(&self, dim: &matrix::Dim, board: &mut [u8]) -> error::Returns<()> {
        for (at, tile, through) in self.squares(dim)? {
            if board[at] != tile {
                return Err("the board does not hold the move's tiles".into());
            }
            if !through {
                board[at] = 0;
            }
        }
        Ok(())
    }

    // whether it fits the board before it: each tile it places on an empty
    // square, and each it plays through there
    pub fn fits(&self, dim: &matrix::Dim, board: &[u8]) -> bool {
        self.squares(dim).is_ok_and(|squares| {
            (squares.iter()).all(|&(at, tile, through)| {
                if through {
                    board[at] == tile
                } else {
                    board[at] == 0
                }
            })
        })
    }

    // the placement a play's word makes (0 for a tile played through, read
    // from the board it is played on)
    pub fn of_word(
        dim: &matrix::Dim,
        board: &[u8],
        (down, lane, idx): (bool, i8, i8),
        word: &[u8],
    ) -> error::Returns<Self> {
        let mut place = Self {
            down,
            lane,
            idx,
            tiles: word.iter().map(|&tile| (tile, tile == 0)).collect(),
        };
        let squares = place.squares(dim)?;
        for (held, (at, _, through)) in place.tiles.iter_mut().zip(squares) {
            if through {
                held.0 = board[at];
            }
        }
        Ok(place)
    }

    // written as a move writes it: its coordinate (row then column across,
    // column then row down), a dot, then its word, the tiles played through in
    // parentheses
    pub fn write(
        &self,
        alphabet: &alphabet::Alphabet,
        out: &mut impl std::fmt::Write,
    ) -> error::Returns<()> {
        let column = display::column(if self.down { self.lane } else { self.idx })?;
        let row = i16::from(if self.down { self.idx } else { self.lane }) + 1;
        match self.down {
            true => write!(out, "{column}{row}.")?,
            false => write!(out, "{row}{column}.")?,
        }
        let mut inside = false;
        for &(tile, through) in &self.tiles {
            if through != inside {
                out.write_char(if through { '(' } else { ')' })?;
                inside = through;
            }
            out.write_str(alphabet.of_board(tile).ok_or("no such tile")?)?;
        }
        if inside {
            out.write_char(')')?;
        }
        Ok(())
    }
}

impl Move {
    // a move as written, before any field after it (a rack, which a caller
    // reads for itself): the rest after its dot, if any
    pub fn read<'a>(
        text: &'a str,
        alphabet: &alphabet::Alphabet,
        dim: &matrix::Dim,
    ) -> error::Returns<(Self, Option<&'a str>)> {
        let (first, rest) = match text.split_once('.') {
            Some((first, rest)) => (first, Some(rest)),
            None => (text, None),
        };
        let split = |rest: Option<&'a str>| match rest {
            Some(rest) => match rest.split_once('.') {
                Some((field, after)) => (field, Some(after)),
                None => (rest, None),
            },
            None => ("", None),
        };
        match first {
            "pass" => Ok((Move::Pass, rest)),
            "ex" => {
                let (tiles, rest) = split(rest);
                if !tiles.is_empty() && tiles.bytes().all(|b| b.is_ascii_digit()) {
                    return Ok((Move::Hidden(tiles.parse()?), rest));
                }
                let mut held = Vec::new();
                alphabet::AlphabetReader::new_for_racks(alphabet).set_word(tiles, &mut held)?;
                if held.is_empty() {
                    return Err("an exchange of no tiles".into());
                }
                Ok((Move::Exchange(held), rest))
            }
            "phony" => {
                let (coord, rest) = split(rest);
                let (tiles, rest) = split(rest);
                Ok((Move::Phony(read_place(coord, tiles, alphabet, dim)?), rest))
            }
            coord => {
                let (tiles, rest) = split(rest);
                Ok((Move::Place(read_place(coord, tiles, alphabet, dim)?), rest))
            }
        }
    }

    // written as read: a placement, ex. and the tiles (? for a blank) or how
    // many, pass, or phony. and the placement
    pub fn write(
        &self,
        alphabet: &alphabet::Alphabet,
        out: &mut impl std::fmt::Write,
    ) -> error::Returns<()> {
        match self {
            Move::Place(place) => place.write(alphabet, out)?,
            Move::Exchange(tiles) => write!(out, "ex.{}", alphabet.fmt_rack(tiles))?,
            Move::Hidden(n) => write!(out, "ex.{n}")?,
            Move::Pass => out.write_str("pass")?,
            Move::Phony(place) => {
                out.write_str("phony.")?;
                place.write(alphabet, out)?;
            }
        }
        Ok(())
    }
}

// a placement's coordinate and its word, the tiles in parentheses played
// through
fn read_place(
    coord: &str,
    word: &str,
    alphabet: &alphabet::Alphabet,
    dim: &matrix::Dim,
) -> error::Returns<Place> {
    let at = notation::parse_coord(coord, dim).ok_or("no such coordinate")?;
    let reader = alphabet::AlphabetReader::new_for_plays(alphabet);
    let bytes = word.as_bytes();
    let (mut tiles, mut inside, mut ix) = (Vec::new(), false, 0);
    while ix < bytes.len() {
        match bytes[ix] {
            b'(' if !inside => (inside, ix) = (true, ix + 1),
            b')' if inside => (inside, ix) = (false, ix + 1),
            _ => {
                let (tile, end) = reader.next_tile(bytes, ix).ok_or("no such tile")?;
                tiles.push((tile, inside));
                ix = end;
            }
        }
    }
    if inside || tiles.is_empty() {
        return Err("a word with no tiles, or a parenthesis left open".into());
    }
    Ok(Place {
        down: at.down,
        lane: at.lane,
        idx: at.idx,
        tiles,
    })
}

// the racks of a rack field, a / between them, but not one in brackets
fn each_rack(racks: &str) -> impl Iterator<Item = &str> {
    let mut rest = Some(racks);
    std::iter::from_fn(move || {
        let text = rest?;
        let mut at = 0;
        while let Some(found) = text[at..].find(['/', '[']) {
            let here = at + found;
            if text[here..].starts_with('/') {
                rest = Some(&text[here + 1..]);
                return Some(&text[..here]);
            }
            at = text[here..].find(']').map_or(here + 1, |end| here + end);
        }
        rest = None;
        Some(text)
    })
}

// whether a token begins an operation: a dash and a letter (a negative number
// has a digit after its dash)
fn is_op(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() > 1 && bytes[0] == b'-' && bytes[1].is_ascii_alphabetic()
}

// the operations after a line's four fields, each with its operands
pub(crate) fn read_ops(rest: &[&str]) -> error::Returns<Vec<(String, Vec<String>)>> {
    let mut ops = Vec::<(String, Vec<String>)>::new();
    if rest.first().is_some_and(|first| is_op(first)) {
        for token in rest {
            match token.strip_prefix('-').filter(|_| is_op(token)) {
                Some(name) => ops.push((name.to_ascii_lowercase(), Vec::new())),
                None => match ops.last_mut() {
                    Some((_, operands)) => operands.push(token.to_string()),
                    None => return Err("an operand before any operation".into()),
                },
            }
        }
    } else {
        // the older form: each operation ends with a semicolon
        for op in rest.join(" ").split(';') {
            let mut words = op.split_whitespace();
            if let Some(name) = words.next() {
                let operands = words.map(String::from).collect();
                ops.push((name.to_ascii_lowercase(), operands));
            }
        }
    }
    Ok(ops)
}

impl Cgp {
    // a position read from its line, of this alphabet and board
    pub fn read(
        text: &str,
        alphabet: &alphabet::Alphabet,
        board_layout: &board_layout::BoardLayout,
    ) -> error::Returns<Self> {
        let mut tokens = text.split_whitespace();
        let (Some(board), Some(racks), Some(scores), Some(zeros)) =
            (tokens.next(), tokens.next(), tokens.next(), tokens.next())
        else {
            return Err("a CGP line holds a board, racks, scores, and scoreless turns".into());
        };
        let board = display::BoardFenParser::new(alphabet, board_layout)
            .parse(board)?
            .to_vec();
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let racks = each_rack(racks)
            .map(|rack| {
                let mut tiles = Vec::new();
                reader.set_word(rack, &mut tiles).map(|()| tiles)
            })
            .collect::<error::Returns<Vec<_>>>()?;
        let scores = (scores.split('/'))
            .map(str::parse::<i32>)
            .collect::<Result<Vec<_>, _>>()?;
        if racks.len() != scores.len() {
            return Err("as many racks as scores".into());
        }
        let zero_turns = zeros.parse::<u16>()?;
        let rest = tokens.collect::<Vec<_>>();
        let ops = read_ops(&rest)?;
        Ok(Self {
            board,
            racks,
            scores,
            zero_turns,
            ops,
        })
    }

    // the operands of its first operation of this name, if it has one
    pub fn op(&self, name: &str) -> Option<&[String]> {
        (self.ops.iter())
            .find(|(its, _)| its == name)
            .map(|(_, operands)| &operands[..])
    }

    // its last move (lm), with the score written after it, if it has one
    pub fn last_move(
        &self,
        alphabet: &alphabet::Alphabet,
        dim: &matrix::Dim,
    ) -> Option<error::Returns<(Move, Option<i32>)>> {
        let operands = self.op("lm")?;
        Some((|| {
            let (text, score) = match operands {
                [text] => (text, None),
                [text, score] => (text, Some(score.parse::<i32>()?)),
                _ => return Err("lm MOVE [SCORE]".into()),
            };
            let (read, rest) = Move::read(text, alphabet, dim)?;
            if rest.is_some() {
                return Err("lm MOVE [SCORE], the move with nothing after it".into());
            }
            Ok((read, score))
        })())
    }

    // the line, in the dash form
    pub fn write(
        &self,
        alphabet: &alphabet::Alphabet,
        board_layout: &board_layout::BoardLayout,
    ) -> String {
        use std::fmt::Write as _;
        let mut text = display::BoardFenner::new(alphabet, board_layout, &self.board).to_string();
        for (i, rack) in self.racks.iter().enumerate() {
            text.push(if i == 0 { ' ' } else { '/' });
            write!(text, "{}", alphabet.fmt_rack(rack)).ok();
        }
        for (i, score) in self.scores.iter().enumerate() {
            write!(text, "{}{score}", if i == 0 { ' ' } else { '/' }).ok();
        }
        write!(text, " {}", self.zero_turns).ok();
        for (name, operands) in &self.ops {
            write!(text, " -{name}").ok();
            for operand in operands {
                write!(text, " {operand}").ok();
            }
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_config;

    fn english() -> game_config::GameConfig {
        game_config::make_english_game_config()
    }

    fn read(text: &str) -> Cgp {
        let game_config = english();
        Cgp::read(text, game_config.alphabet(), game_config.board_layout()).unwrap()
    }

    fn written(cgp: &Cgp) -> String {
        let game_config = english();
        cgp.write(game_config.alphabet(), game_config.board_layout())
    }

    // a line read and written again is the same line, its operations in the
    // order written; one in the older form is written in the dash form
    #[test]
    fn a_line_read_writes_back_the_same() {
        for text in [
            "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 EINRST?/ 0/0 0",
            "15/15/15/15/15/15/15/4TEAs7/15/15/15/15/15/15/15 AEIOU/QZ 31/0 0 -lex CSW24 -lm 8E.TEAs 8",
            "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /ABC 0/0 2 -tmr 10000/-2500 -oru -gid x1",
        ] {
            assert_eq!(written(&read(text)), text);
        }
        let older =
            read("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 A/B 1/2 0 lex CSW24; cr double;");
        assert_eq!(older.op("lex"), Some(&["CSW24".to_string()][..]));
        assert_eq!(older.op("cr"), Some(&["double".to_string()][..]));
        assert!(written(&older).ends_with(" 0 -lex CSW24 -cr double"));
    }

    // a negative timer is an operand, not an operation
    #[test]
    fn a_negative_number_is_an_operand() {
        let cgp = read("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 A/ 0/0 0 -tmr 5/-3 -to 60000");
        assert_eq!(cgp.op("tmr"), Some(&["5/-3".to_string()][..]));
        assert_eq!(cgp.op("to"), Some(&["60000".to_string()][..]));
        assert_eq!(cgp.racks, [vec![1], vec![]]);
    }

    // the last move says which tiles it placed and which it played through,
    // and taken off the board gives the board before it
    #[test]
    fn the_last_move_comes_off_the_board() {
        let game_config = english();
        let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
        let cgp = read("15/15/15/15/15/15/15/5TEAs6/15/15/15/15/15/15/15 A/ 0/9 0 -lm 8F.T(EA)s 6");
        let Some(Ok((Move::Place(place), Some(6)))) = cgp.last_move(alphabet, dim) else {
            panic!("no last move read");
        };
        assert_eq!(place.word(), [20, 0, 0, 0x80 | 19]);
        let mut board = cgp.board.clone();
        place.take_off(dim, &mut board).unwrap();
        assert_eq!(&board[7 * 15 + 5..][..4], [0, 5, 1, 0]);
        assert!(place.fits(dim, &board));
        assert!(!place.fits(dim, &cgp.board));
        let again = Place::of_word(dim, &board, (false, 7, 5), &place.word()).unwrap();
        let mut text = String::new();
        again.write(alphabet, &mut text).unwrap();
        assert_eq!(text, "8F.T(EA)s");
        // a move on a board not holding it is refused
        let mut empty = vec![0; board.len()];
        assert!(place.take_off(dim, &mut empty).is_err());
    }

    // each kind of move reads and writes back the same; a down placement is
    // column first
    #[test]
    fn each_kind_of_move_reads_and_writes_back() {
        let game_config = english();
        let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
        for text in [
            "H8.(Q)I",
            "ex.?EI",
            "ex.3",
            "pass",
            "phony.8D.ZAX",
            "8d.ZAX",
        ] {
            let (read, rest) = Move::read(text, alphabet, dim).unwrap();
            assert_eq!(rest, None);
            let mut again = String::new();
            read.write(alphabet, &mut again).unwrap();
            assert_eq!(again, text.replace("8d", "8D"));
        }
        let (read, rest) = Move::read("8D.QI.EIQRST?", alphabet, dim).unwrap();
        assert!(matches!(read, Move::Place(Place { down: false, .. })));
        assert_eq!(rest, Some("EIQRST?"));
        for bad in ["8D.", "8D.(QI", "ex.", "Z99.QI"] {
            assert!(Move::read(bad, alphabet, dim).is_err(), "{bad}");
        }
    }

    // a tile of more than one letter is written in brackets, as its alphabet
    // labels it, and read back
    #[test]
    fn a_tile_of_more_than_one_letter_is_bracketed() {
        let game_config = game_config::make_spanish_game_config();
        let (alphabet, layout) = (game_config.alphabet(), game_config.board_layout());
        let text = "15/15/15/15/15/15/15/7[CH]E6/15/15/15/15/15/15/15 [CH]AC/ 0/7 0";
        let cgp = Cgp::read(text, alphabet, layout).unwrap();
        assert_eq!(cgp.racks[0].len(), 3);
        assert_eq!(cgp.write(alphabet, layout), text);
    }
}
