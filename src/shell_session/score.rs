// Copyright (C) 2020-2026 Andy Kurnia.

use super::{PlayerKind, Session, completed, coordinates};
use std::io::Write;
use wolges::{equity, error, game_state, matrix, movegen, notation, play_scorer};

const USAGE: &str =
    "score MOVE ..., each MOVE as play takes it: pass, exch TILES, 8D WORD, or N of the last list";

impl Session {
    // each move given (as play takes it, several in a row), checked and scored
    // on the position shown without being played, the side to move's rack as
    // play takes it, a line each: its equity and the move as the scorer writes
    // it (with the move as typed, where it was written otherwise), then the
    // words it makes that the lexicon lacks; or the move as typed and why it
    // is no move there
    pub(super) fn score(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        let mut rest = args;
        while !rest.is_empty() {
            let taken = match rest {
                [pass, ..] if pass == "pass" => 1,
                // move N of the last list of moves shown
                [n, ..] if n.parse::<usize>().is_ok() => 1,
                [_, _, ..] => 2,
                _ => return Err(USAGE.into()),
            };
            let (typed, after) = rest.split_at(taken);
            rest = after;
            if let Err(e) = self.score_one(typed, out) {
                let dim = self.game_config.board_layout().dim();
                write_typed(out, typed, (self.flipped(), dim))?;
                writeln!(out, ": {e}")?;
            }
        }
        Ok(())
    }

    // a move as typed, scored as score says, its line written only once it is
    fn score_one(&mut self, typed: &[String], out: &mut impl Write) -> error::Returns<()> {
        // N, move N of the last list of moves shown, as play writes it
        let written = match typed {
            [n] if n.parse::<usize>().is_ok() => self.move_written_out(typed)?,
            _ => typed.to_vec(),
        };
        let typed = &written[..];
        // what a player given held, as play takes it: what it was known to
        // hold, plus whatever the move needs that was not there
        let given = matches!(self.players[self.state.turn as usize], PlayerKind::Given);
        let needed = given.then(|| self.tiles_needed(typed)).transpose()?;
        let read = needed.as_ref().map_or(typed, |(_, read, _)| &read[..]);
        let dim = self.game_config.board_layout().dim();
        let play = match read {
            [pass] if pass == "pass" => movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            [exch, tiles] if exch == "exch" => {
                self.readers.typed_tiles(tiles, &mut self.play_tiles)?;
                movegen::Play::Exchange {
                    tiles: self.play_tiles[..].into(),
                }
            }
            [coord, word] => {
                let coord = notation::parse_coord(coord, dim).ok_or("no such coordinate")?;
                let (readers, v) = (&self.readers, &mut self.play_tiles);
                readers.place_word(&self.state.board_tiles, dim, &coord, word, v)?;
                movegen::Play::Place {
                    down: coord.down,
                    lane: coord.lane,
                    idx: coord.idx,
                    word: self.play_tiles[..].into(),
                    score: equity::Equity::ZERO,
                }
            }
            _ => return Err(USAGE.into()),
        };
        let mut scratch = self.score_state.take();
        let state = match needed {
            Some((tiles, _, hidden)) => {
                let state =
                    scratch.get_or_insert_with(|| game_state::GameState::new(&self.game_config));
                state.clone_from(&self.state);
                let mover = state.turn as usize;
                state.players[mover].rack = match hidden {
                    true => tiles,
                    false => completed(&state.players[mover].rack, &tiles),
                };
                &*state
            }
            None => &self.state,
        };
        let held_walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &held_walk,
            &self.klv,
        );
        let state = &*self.exchange_checked(state, &play);
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let (invalid, ends) = &mut self.score_words;
        let scored = (self.play_scorer).score_play(board_snapshot, state, play, (invalid, ends));
        self.score_state = scratch;
        let (canonical, play, equity) = match scored? {
            play_scorer::ScoredPlay::Refused(e) => return Err(e),
            play_scorer::ScoredPlay::Scored {
                canonical,
                play,
                equity,
            } => (canonical, play, equity),
        };
        write!(
            out,
            "{:>8.3} {}",
            equity::Equity::new(equity).as_f64(),
            coordinates::shown_text(
                coordinates::written(play.fmt(board_snapshot)?.to_string()),
                flipped,
                dim
            )
        )?;
        if !canonical {
            write!(out, ", typed ")?;
            write_typed(out, typed, (flipped, dim))?;
        }
        let alphabet = self.game_config.alphabet();
        let starts = std::iter::once(0).chain(ends.iter().copied());
        for (k, (from, &to)) in starts.zip(ends.iter()).enumerate() {
            let before = if k == 0 {
                "; not in the lexicon: "
            } else {
                ", "
            };
            write!(out, "{before}")?;
            for &tile in &invalid[from..to] {
                write!(
                    out,
                    "{}",
                    alphabet.of_board(tile).ok_or("a tile has no name")?
                )?;
            }
        }
        writeln!(out)?;
        Ok(())
    }
}

// a move as typed, its words a space apart
fn write_typed(
    out: &mut impl Write,
    typed: &[String],
    (flipped, dim): (bool, &matrix::Dim),
) -> std::io::Result<()> {
    write!(
        out,
        "{}",
        coordinates::shown_text(typed.join(" "), flipped, dim)
    )
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // five moves from AETAETE on an empty board, none of them played: AT; TEA
    // away from the star; an exchange typed out of tile order; a pass; and
    // TATE, which the lexicon lacks
    #[test]
    fn score_checks_and_scores_each_move_without_playing_it() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE"] {
            run(&mut session, line).unwrap();
        }
        let words = "8G AT 8D TEA exch TEA pass 8E TATE"
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        session.score(&words, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 5, "{text}");
        assert!(lines[0].ends_with(" 8G AT 4"), "{text}");
        assert_eq!(lines[1], "8D TEA: word does not cover starting square");
        assert!(lines[2].ends_with(" Exch. AET, typed exch TEA"), "{text}");
        assert!(lines[3].ends_with(" Pass"), "{text}");
        assert!(
            lines[4].ends_with(" 8E TATE 8; not in the lexicon: TATE"),
            "{text}"
        );
        assert!(session.game.as_ref().unwrap().turns.is_empty());
        assert!(session.score(&words[..1], &mut Vec::new()).is_err());
    }
}
