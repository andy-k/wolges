// Copyright (C) 2020-2026 Andy Kurnia.

use super::{kwg, movegen};

// an empty square with a tile beside it, by its row and column, and the
// letters a tile placed there may be, a bit (1 << tile) each: those that make
// the run of tiles across through it a word, and those that make the run down
// through it one, with bit 0 where a tile is beside it that way and 0 where
// none is
pub struct Hook {
    pub row: i8,
    pub col: i8,
    pub across: u64,
    pub down: u64,
}

// into hooks, every empty square beside a tile, row by row
pub fn hooks_into<
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    move_generator: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    hooks: &mut Vec<Hook>,
) {
    let board_tiles = board_snapshot.board_tiles;
    let cols = board_snapshot.game_config.board_layout().dim().cols as usize;
    hooks.clear();
    move_generator.gen_hooks(board_snapshot, |at, down, across| {
        if board_tiles[at] == 0 && down | across != 0 {
            hooks.push(Hook {
                row: (at / cols) as i8,
                col: (at % cols) as i8,
                across,
                down,
            });
        }
    });
}

// the letters of a set as Hook holds one, in tile order: none where no tile is
// beside the square that way
pub fn letters(bits: u64, alphabet_len: u8) -> Option<impl Iterator<Item = u8>> {
    (bits != 0).then(move || (1..alphabet_len).filter(move |&tile| bits >> tile & 1 != 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, build, game_config, klv};

    const A: u8 = 1;
    const C: u8 = 3;
    const E: u8 = 5;
    const S: u8 = 19;
    const T: u8 = 20;

    // a few words, as a graph of the words or of their alphagrams
    fn tiny_lexicon(jumbled: bool) -> std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        let mut words = [
            &[A, T][..],
            &[T, A],
            &[A, S],
            &[E, S],
            &[E, T],
            &[C, A, T],
            &[A, C, T],
            &[C, A, T, S],
            &[S, C, A, T],
            &[A, C, T, S],
            &[E, A, T],
            &[A, T, E],
            &[T, E, A],
            &[E, T, A],
            &[E, A, T, S],
            &[S, E, A, T],
            &[T, E, A, S],
            &[S, A, T],
            &[S, E, T],
        ]
        .iter()
        .map(|&word| word.into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = if jumbled {
            build::build(
                build::BuildContent::DawgOnly,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &build::make_alphagrams(&words).unwrap(),
            )
        } else {
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
        }
        .unwrap();
        std::sync::Arc::new(
            kwg::Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
                piece.copy_from_slice(&bytes[at..at + piece.len()])
            })
            .unwrap(),
        )
    }

    type HookLetters = (i8, i8, Option<Vec<u8>>, Option<Vec<u8>>);

    // each square beside CAT, across row 7 from column 6, as (row, col,
    // across, down), a list of letters for each, none where no tile is beside
    fn hooks_of(game_config: &game_config::GameConfig, jumbled: bool) -> Vec<HookLetters> {
        let kwg = tiny_lexicon(jumbled);
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut board_tiles = vec![0u8; 15 * 15];
        board_tiles[7 * 15 + 6..][..3].copy_from_slice(&[C, A, T]);
        let vocab = movegen::Vocab::bare(&kwg);
        let mut hooks = Vec::new();
        hooks_into(
            &mut movegen::KurniaMoveGenerator::new(game_config),
            &movegen::BoardSnapshot::new(&board_tiles, game_config, &vocab, &klv),
            &mut hooks,
        );
        let alphabet_len = game_config.alphabet().len();
        let listed = |bits: u64| letters(bits, alphabet_len).map(Iterator::collect);
        (hooks.iter())
            .map(|hook| (hook.row, hook.col, listed(hook.across), listed(hook.down)))
            .collect()
    }

    // every empty square beside CAT, row by row. Above C nothing makes a word
    // down; above A, T (ta); above T, A or E (at, et); left of CAT, S (scat);
    // right of it, S (cats); below C nothing; below A, S or T (as, at); below
    // T, A (ta)
    #[test]
    fn hooks_give_the_letters_that_fit_every_empty_square_beside_a_tile() {
        let game_config = game_config::make_english_game_config();
        assert_eq!(
            hooks_of(&game_config, false),
            [
                (6, 6, None, Some(vec![])),
                (6, 7, None, Some(vec![T])),
                (6, 8, None, Some(vec![A, E])),
                (7, 5, Some(vec![S]), None),
                (7, 9, Some(vec![S]), None),
                (8, 6, None, Some(vec![])),
                (8, 7, None, Some(vec![S, T])),
                (8, 8, None, Some(vec![A])),
            ]
        );
    }

    // the same under jumbled rules, on a graph of the words' alphagrams: a
    // run's tiles and the letter make a word in any order, so above A, S as
    // well as T (as), and below T, E as well as A (et)
    #[test]
    fn hooks_under_jumbled_rules_take_the_letters_in_any_order() {
        let game_config = game_config::make_english_game_config().jumbled();
        assert_eq!(
            hooks_of(&game_config, true),
            [
                (6, 6, None, Some(vec![])),
                (6, 7, None, Some(vec![S, T])),
                (6, 8, None, Some(vec![A, E])),
                (7, 5, Some(vec![S]), None),
                (7, 9, Some(vec![S]), None),
                (8, 6, None, Some(vec![])),
                (8, 7, None, Some(vec![S, T])),
                (8, 8, None, Some(vec![A, E])),
            ]
        );
    }
}
