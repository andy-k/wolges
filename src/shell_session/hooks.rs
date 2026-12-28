// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Session, a_line, coordinates};
use crate::game_kind::{Arms, GameKind};
use crate::{display, error, hooks, movegen};
use std::io::Write;

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // each empty square beside a tile on the board shown, row by row, with the
    // letters a tile placed there may be to make a word with the tiles beside
    // it, across and down: none where tiles are beside it that way but no
    // letter makes a word, and the way left out where no tile is beside it.
    // With grid, the board instead, each empty square marked by the ways a
    // letter placed there makes a word, a legend under it
    pub(super) fn hooks(&mut self, grid: bool, out: &mut impl Write) -> error::Returns<()> {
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
        K::hooks_into(&mut self.move_generator, board_snapshot, &mut self.hooks);
        if grid {
            return self.hooks_grid(out);
        }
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
                    write!(
                        out,
                        "{}",
                        alphabet.of_rack(tile).ok_or("a tile has no name")?
                    )?;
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

    // the board, each empty square of the hooks listed last marked by the ways
    // some letter placed there makes a word: across only, down only, or both
    // at once (one letter making both words); the rest a dot
    fn hooks_grid(&self, out: &mut impl Write) -> error::Returns<()> {
        let [across_only, down_only, both, neither] = K::HOOK_MARKS;
        let layout = self.game_config.board_layout();
        let cols = layout.dim().cols as usize;
        // a square's mark from the last hook there some letter fits, read
        // where the board is drawn
        let mark = |row: i8, col: i8| {
            let at = row as usize * cols + col as usize;
            (self.hooks.iter().rev())
                .filter(|hook| hook.row as usize * cols + hook.col as usize == at)
                .find_map(|hook| {
                    // the lowest bit says a tile is beside the square that
                    // way; the letters are the other bits, any letter fitting
                    // a way with no tile
                    let way = |bits: u64| match bits {
                        0 => (false, !1),
                        _ => (true, bits & !1),
                    };
                    let ((across, across_fit), (down, down_fit)) =
                        (way(hook.across), way(hook.down));
                    (across_fit & down_fit != 0).then_some(match (across, down) {
                        (true, true) => both,
                        (true, false) => across_only,
                        _ => down_only,
                    })
                })
                .unwrap_or(neither)
        };
        display::write_board_marking(
            out,
            self.game_config.alphabet(),
            layout,
            &self.state.board_tiles,
            &mark,
            self.flipped(),
        )?;
        writeln!(
            out,
            "{across_only} {} across only, {down_only} down only, {both} both, {neither} no {}",
            a_line::<K>(),
            K::TILE
        )?;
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
        session.hooks(false, &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "  7G  down AET\n  7H  down AET\n  7I  down AET\n  8F  across none\n  8J  across none\n  9G  down AET\n  9H  down AET\n  9I  down AET\n"
        );
    }

    // AET across from 8G on a board laid out as board shows it: each square
    // above and below a tile down only, those before and after it no letter, a
    // legend under it
    #[test]
    fn hooks_grid_marks_each_square_by_its_ways() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        session.hooks(true, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 15 + 4 + 1, "{text}");
        assert_eq!(lines[0], "   A B C D E F G H I J K L M N O", "{text}");
        assert_eq!(lines[8], " 7|. . . . . . | | | . . . . . .|7", "{text}");
        assert_eq!(lines[9], " 8|. . . . . . A E T . . . . . .|8", "{text}");
        assert_eq!(lines[10], " 9|. . . . . . | | | . . . . . .|9", "{text}");
        assert_eq!(lines[2], " 1|. . . . . . . . . . . . . . .|1", "{text}");
        assert!(lines[19].starts_with("- a word across only, "), "{text}");
        // AT across from 8G and a T at 9H under its T: 9G takes a letter
        // making both words at once, 8F, 8I, and 9I across only, 7G, 7H, and
        // 10H down only
        session = super::super::tests::session();
        for line in [
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "rack AEETTAE",
            "play H8 .T",
        ] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        session.hooks(true, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines[8], " 7|. . . . . . | | . . . . . . .|7", "{text}");
        assert_eq!(lines[9], " 8|. . . . . - A T - . . . . . .|8", "{text}");
        assert_eq!(lines[10], " 9|. . . . . . + T - . . . . . .|9", "{text}");
        assert_eq!(lines[11], "10|. . . . . . . | . . . . . . .|10", "{text}");
    }
}
