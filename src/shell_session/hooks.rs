// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Session, coordinates};
use std::io::Write;
use wolges::{error, hooks, movegen};

impl Session {
    // each empty square beside a tile on the board shown, row by row, with the
    // letters a tile placed there may be to make a word with the tiles beside
    // it, across and down: none where tiles are beside it that way but no
    // letter makes a word, and the way left out where no tile is beside it
    pub(super) fn hooks(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        if !args.is_empty() {
            return Err("hooks takes nothing more".into());
        }
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let held_walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &held_walk,
            &self.klv,
        );
        hooks::hooks_into(&mut self.move_generator, board_snapshot, &mut self.hooks);
        let alphabet = self.game_config.alphabet();
        let flipped = self.flipped();
        for hook in &self.hooks {
            let (row, col) = (hook.row, hook.col);
            write!(out, "{}", coordinates::Square { row, col, flipped })?;
            for (way, bits) in [("across", hook.across), ("down", hook.down)] {
                let Some(letters) = hooks::letters(bits, alphabet.len()) else {
                    continue;
                };
                write!(out, "  {way} ")?;
                let mut any = false;
                for tile in letters {
                    write!(out, "{}", alphabet.of_rack(tile).unwrap_or("?"))?;
                    any = true;
                }
                if !any {
                    write!(out, "none")?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // AET across from 8G: above and below each tile, each of A, E, and T makes
    // a word of two; before and after it, no tile makes a word of four
    #[test]
    fn hooks_list_each_square_beside_a_tile_with_its_letters() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        session.hooks(&[], &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "  7G  down AET\n  7H  down AET\n  7I  down AET\n  8F  across none\n  8J  across none\n  9G  down AET\n  9H  down AET\n  9I  down AET\n"
        );
        assert!(session.hooks(&["x".to_string()], &mut Vec::new()).is_err());
    }
}
