// Copyright (C) 2020-2026 Andy Kurnia.

// coordinates flipped, as German players write them: the rows lettered and the
// columns numbered, the row's label still first for a play across (H4, the
// standard 8D) and the column's first for a play down (4H, the standard D8).
// Only what the shell shows and what is typed at it are flipped; what it logs,
// saves, and reads from a file stays standard, since any other tool would read
// a file written flipped as the game mirrored across its diagonal

use super::{Session, commands};
use std::io::Write;
use wolges::{display, error, kwg, matrix, movegen, notation};

// the commands that take a coordinate typed: a move, as play takes one, or a
// square
const TAKES_COORDINATES: &[&str] = &["play", "p", "sim", "endgame", "score", "threats"];

// one part of a coordinate traded: a number for its letters, letters for its
// number (1 for A)
fn traded_part(part: &str) -> Option<String> {
    if part.bytes().all(|c| c.is_ascii_digit()) {
        let at = part.parse::<i8>().ok()?.checked_sub(1)?;
        Some(display::column(at).ok()?.to_string())
    } else if part.bytes().all(|c| c.is_ascii_alphabetic()) {
        let at = display::str_to_column_usize_ignore_case(part.as_bytes())?;
        Some(at.checked_add(1)?.to_string())
    } else {
        None
    }
}

// a coordinate's text with its number and its letters traded, in their order:
// 8D and H4 are each the other's, as are D8 and 4H; None for any text not a
// number and letters, in either order
pub(super) fn traded(coord: &str) -> Option<String> {
    let digit_first = coord.bytes().next()?.is_ascii_digit();
    let at = coord
        .bytes()
        .position(|c| c.is_ascii_digit() != digit_first)?;
    let (first, second) = coord.split_at(at);
    Some(traded_part(first)? + &traded_part(second)?)
}

impl Session {
    // whether coordinates are shown and typed flipped
    pub(super) fn flipped(&self) -> bool {
        self.flipped.load(std::sync::atomic::Ordering::Relaxed)
    }

    // coordinates [standard | flipped]: set how coordinates are shown and
    // typed, and say how they are now
    pub(super) fn coordinates_command(
        &mut self,
        which: Option<commands::Coordinates>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        if let Some(which) = which {
            let flipped = matches!(which, commands::Coordinates::Flipped);
            (self.flipped).store(flipped, std::sync::atomic::Ordering::Relaxed);
        }
        if self.flipped() {
            writeln!(
                out,
                "coordinates flipped: rows lettered, columns numbered, a play across from 8D shown and typed as H4, down from D8 as 4H; the log, save, and GCG files stay standard"
            )?;
        } else {
            writeln!(
                out,
                "coordinates standard: rows numbered, columns lettered, a play across from 8D, down from D8"
            )?;
        }
        Ok(())
    }

    // a line typed, its words split, with each coordinate it gives flipped
    // made standard, as the commands read it and the log keeps it: None when
    // the coordinates are standard or the line gives none
    pub(super) fn typed_standard(&self, words: &[String]) -> Option<Vec<String>> {
        if !self.flipped()
            || !words
                .first()
                .is_some_and(|word| TAKES_COORDINATES.contains(&&word[..]))
        {
            return None;
        }
        let dim = self.game_config.board_layout().dim();
        let mut changed = false;
        let standard = (words.iter().enumerate())
            .map(|(at, word)| {
                // a flag's value after an = is read as the word after it is
                let (flag, value) = match word.split_once('=') {
                    Some((flag, value)) if flag.starts_with("--") => (&word[..=flag.len()], value),
                    _ => ("", &word[..]),
                };
                let bare = value.trim_end_matches(',');
                let comma = &value[bare.len()..];
                match traded(bare) {
                    Some(text) if at > 0 && notation::parse_coord(&text, dim).is_some() => {
                        changed = true;
                        format!("{flag}{text}{comma}")
                    }
                    _ => word.clone(),
                }
            })
            .collect::<Vec<_>>();
        changed.then_some(standard)
    }

    // a move as the library writes it (8D RAT 6, Exch. ABC, Pass), its
    // coordinate shown as set
    pub(super) fn shown_play<N: kwg::Node, L: kwg::Node>(
        &self,
        play: &movegen::Play,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    ) -> error::Returns<String> {
        let text = written(play.fmt(board_snapshot)?.to_string());
        Ok(self.shown_text(text))
    }

    // a line or a move's text written with standard coordinates, each word a
    // coordinate shown as set (only a coordinate has a number and letters)
    pub(super) fn shown_text(&self, text: String) -> String {
        shown_text(text, self.flipped(), self.game_config.board_layout().dim())
    }
}

// a move's text as the library writes it (8D RAT 6), its word written so that
// it reads back as the same move: real tiles in capitals and blanks small, a
// word of no real tile each blank with a ? before it (8D ?a?t)
pub(super) fn written(text: String) -> String {
    let mut words = text.split(' ');
    let (Some(coord), Some(word)) = (words.next(), words.next()) else {
        return text;
    };
    if !coord.bytes().any(|b| b.is_ascii_digit())
        || word.chars().any(char::is_uppercase)
        || !word.chars().any(char::is_lowercase)
    {
        return text;
    }
    let mut marked = String::with_capacity(2 * word.len());
    for c in word.chars() {
        if c.is_lowercase() {
            marked.push('?');
        }
        marked.push(c);
    }
    let rest = words.map(|word| format!(" {word}")).collect::<String>();
    format!("{coord} {marked}{rest}")
}

// the same, for one who holds no session: flipped or not, on a board of dim
pub(super) fn shown_text(text: String, flipped: bool, dim: &matrix::Dim) -> String {
    if !flipped {
        return text;
    }
    let mut shown = String::with_capacity(text.len());
    for (at, word) in text.split(' ').enumerate() {
        if at > 0 {
            shown.push(' ');
        }
        match traded(word) {
            Some(flipped) if notation::parse_coord(word, dim).is_some() => shown.push_str(&flipped),
            _ => shown.push_str(word),
        }
    }
    shown
}

// a square as a list of squares shows it, its row then its column as a play
// across from it reads, the row's label right-aligned in three columns: 8D as
// "  8D", or flipped, as "  H4"
pub(super) struct Square {
    pub(super) row: i8,
    pub(super) col: i8,
    pub(super) flipped: bool,
}

impl std::fmt::Display for Square {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let as_letters = |at: i8| display::column(at).map_err(|_| std::fmt::Error);
        if self.flipped {
            let row = as_letters(self.row)?.to_string();
            write!(f, "{row:>3}{}", i16::from(self.col) + 1)
        } else {
            write!(f, "{:>3}{}", i16::from(self.row) + 1, as_letters(self.col)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{printing, run, run_words, session};
    use super::*;

    #[test]
    fn a_coordinate_trades_its_number_and_its_letters() {
        for (standard, flipped) in [("8D", "H4"), ("D8", "4H"), ("15O", "O15"), ("A1", "1A")] {
            assert_eq!(traded(standard).as_deref(), Some(flipped));
            assert_eq!(traded(flipped).as_deref(), Some(standard));
        }
        assert_eq!(traded("h4").as_deref(), Some("8D"));
        for bad in ["", "8", "D", "8D8", "D8D", "0D", "-8D", "8.D", "8D,"] {
            assert!(traded(bad).is_none(), "{bad:?}");
        }
    }

    // what a command says, run with the setting given
    fn said(session: &mut Session, which: Option<commands::Coordinates>) -> error::Returns<String> {
        let mut out = Vec::new();
        session.coordinates_command(which, &mut out)?;
        Ok(String::from_utf8(out)?)
    }

    #[test]
    fn coordinates_say_how_they_are_shown_and_typed() {
        let mut session = session();
        assert!(
            said(&mut session, None)
                .unwrap()
                .starts_with("coordinates standard")
        );
        assert!(
            said(&mut session, Some(commands::Coordinates::Flipped))
                .unwrap()
                .starts_with("coordinates flipped")
        );
        assert!(session.flipped());
        assert!(
            said(&mut session, None)
                .unwrap()
                .starts_with("coordinates flipped")
        );
        assert!(
            said(&mut session, Some(commands::Coordinates::Standard))
                .unwrap()
                .starts_with("coordinates standard")
        );
        assert!(!session.flipped());
        // a setting of the display, never logged
        run(&mut session, "coordinates flipped").unwrap();
        assert!(session.flipped());
        assert_eq!(session.log.lines().count(), 0);
    }

    // a play typed flipped is the play typed standard: the same board, logged
    // the same, as standard; a file's line is standard whatever the setting
    #[test]
    fn a_play_typed_flipped_is_the_play_typed_standard() {
        let mut standard = session();
        let mut flipped = session();
        run(&mut flipped, "coordinates flipped").unwrap();
        // across from row 8's 7th square, then in a new game, down from column
        // 8's 7th: each the other's text, standard and flipped
        let lines = [
            ("new 7", "new 7"),
            ("rack AETAETE", "r AETAETE"),
            ("play 8G AET", "play H7 AET"),
            ("new 7", "new 7"),
            ("rack AETAETE", "rack AETAETE"),
            ("play H7 AET", "p 8G AET"),
        ];
        for (typed_standard, typed_flipped) in lines {
            run(&mut standard, typed_standard).unwrap();
            run(&mut flipped, typed_flipped).unwrap();
            assert_eq!(standard.state.board_tiles, flipped.state.board_tiles);
        }
        let log = |session: &Session| session.log.lines().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(log(&standard), log(&flipped));
        assert!(log(&flipped).iter().any(|line| line == "play H7 AET"));
        // GCG stays standard
        assert_eq!(standard.gcg_text().unwrap(), flipped.gcg_text().unwrap());
        assert!(flipped.gcg_text().unwrap().contains(" H7 AET "));
        // what save writes, source replays to the same game, whatever the
        // setting where it is read
        for setting in ["standard", "flipped"] {
            let mut replayed = session();
            run(&mut replayed, &format!("coordinates {setting}")).unwrap();
            for line in log(&flipped) {
                let words = line
                    .split_whitespace()
                    .map(String::from)
                    .collect::<Vec<_>>();
                run_words(&mut replayed, &line, &words, false).unwrap();
            }
            assert_eq!(replayed.state.board_tiles, flipped.state.board_tiles);
            assert_eq!(replayed.gcg_text().unwrap(), flipped.gcg_text().unwrap());
            assert_eq!(log(&replayed), log(&flipped));
        }
        // a coordinate typed flipped that is not on the board stays as typed,
        // and the play fails as standard play fails on it
        assert!(run(&mut flipped, "play P1 AE").is_err());
    }

    // only the commands that take a coordinate have one made standard, each
    // such word (one ending a move in a list keeping its comma)
    #[test]
    fn only_the_coordinates_typed_are_made_standard() {
        let mut session = session();
        let words = |line: &str| {
            line.split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>()
        };
        assert_eq!(session.typed_standard(&words("play H4 AT")), None);
        run(&mut session, "coordinates flipped").unwrap();
        for (typed, standard) in [
            ("play H4 AT", "play 8D AT"),
            ("p 4H AT", "p D8 AT"),
            ("endgame --only H4 AT, 4H TA", "endgame --only 8D AT, D8 TA"),
            ("endgame --only 2, H4, 3", "endgame --only 2, 8D, 3"),
            ("sim add H4 AT --bonus 5", "sim add 8D AT --bonus 5"),
            ("score H4 AT 4H TA", "score 8D AT D8 TA"),
            (
                "threats H4 AT --count 3 --square O15",
                "threats 8D AT --count 3 --square 15O",
            ),
            (
                "threats --count=3 --square=H4",
                "threats --count=3 --square=8D",
            ),
        ] {
            assert_eq!(session.typed_standard(&words(typed)), Some(words(standard)));
        }
        for typed in [
            "note H4 was good",
            "play AT",
            "play exch AET",
            "gen 5",
            "play P1 AT",
        ] {
            assert_eq!(session.typed_standard(&words(typed)), None, "{typed}");
        }
    }

    // a session's lines said at a terminal with the prompt shown, the line
    // run, said
    fn said_to(session: &mut Session, said: &std::sync::Mutex<Vec<String>>, line: &str) -> String {
        said.lock().unwrap().clear();
        run(session, line).unwrap();
        said.lock().unwrap().concat()
    }

    // gen lists each move's coordinate flipped once set, the moves otherwise
    // the same; and the moves played, a bot's said, and hooks the same way
    #[test]
    fn what_the_shell_shows_is_flipped_once_set() {
        let (mut session, said) = printing();
        session.prompt_shown(true);
        for line in ["new 7", "rack AETAETE"] {
            run(&mut session, line).unwrap();
        }
        let standard = said_to(&mut session, &said, "gen 5");
        run(&mut session, "coordinates flipped").unwrap();
        let flipped = said_to(&mut session, &said, "gen 5");
        assert_eq!(standard.lines().count(), 5);
        let mut traded_any = false;
        for (standard, flipped) in standard.lines().zip(flipped.lines()) {
            let standard = standard.split_whitespace().collect::<Vec<_>>();
            let flipped = flipped.split_whitespace().collect::<Vec<_>>();
            assert_eq!(standard.len(), flipped.len());
            for (standard, flipped) in standard.iter().zip(&flipped) {
                if standard != flipped {
                    assert_eq!(traded(standard).as_deref(), Some(*flipped));
                    traded_any = true;
                }
            }
        }
        assert!(traded_any);
        // the list shown flipped plays by number as typed standard
        let first = flipped
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>();
        let played = said_to(&mut session, &said, "play 1");
        assert!(played.starts_with(&format!("1: play {} {}", first[2], first[3])));
        assert!(session.log.lines().last().unwrap().starts_with("play 8"));
        let listed = said_to(&mut session, &said, "list");
        assert!(
            listed.contains(&format!("{} {}", first[2], first[3])),
            "{listed}"
        );
        let mut hooks = Vec::new();
        session.hooks(false, &mut hooks).unwrap();
        let hooks = String::from_utf8(hooks).unwrap();
        assert!(hooks.lines().all(|line| line.starts_with("  H")
            || line.starts_with("  G")
            || line.starts_with("  I")));
        assert!(
            Square {
                row: 7,
                col: 3,
                flipped: true
            }
            .to_string()
                == "  H4"
        );
        assert!(
            Square {
                row: 7,
                col: 3,
                flipped: false
            }
            .to_string()
                == "  8D"
        );
        assert!(
            Square {
                row: 14,
                col: 14,
                flipped: true
            }
            .to_string()
                == "  O15"
        );
    }
}
