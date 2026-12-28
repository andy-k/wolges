// Copyright (C) 2020-2026 Andy Kurnia.

use super::{bites, build, endgame, error, game_config, infer, kwg, move_picker, movegen};

// whether a graph of the lexicon pruned for a board pays for this many
// searches on it (none counting as one), as a sim decides it for itself: by
// the bag the tiles off the board leave once the player to move holds so many
// and every other a full rack, and whether a blank is off the board, the
// searches taken as the decisions that share the graph, each of no limit on
// its iterations
pub fn pays(
    game_config: &game_config::GameConfig,
    board_tiles: &[u8],
    mover: usize,
    uses: usize,
) -> bool {
    let alphabet = game_config.alphabet();
    let on_board = board_tiles.iter().filter(|&&tile| tile != 0).count();
    let off_board = usize::from(alphabet.num_tiles()).saturating_sub(on_board);
    let others = usize::from(game_config.num_players()) - 1;
    let racks = mover + others * usize::from(game_config.rack_size());
    let blanks_on_board = board_tiles.iter().filter(|&&tile| tile & 0x80 != 0).count();
    move_picker::late_graph_pays(
        off_board.saturating_sub(racks),
        blanks_on_board < usize::from(alphabet.freq(0)),
        u64::MAX,
        uses,
    )
}

// the graph of the lexicon's words the board can still take, whatever the
// racks, as a sim or an endgame of that board prunes its own: the words found
// into words, then built by builder into a graph in kbwg's layout, its bytes
// held by builder. Each growth of the prune and of the build is taken within
// memory, if given; none where it has not room
pub fn pruned_bytes<'b, N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    memory: Option<&endgame::MemoryLimit>,
    words: &mut Vec<bites::Bites>,
    builder: &'b mut build::Builder,
) -> error::Returns<Option<&'b [u8]>> {
    pruned_bytes_without(move_generator, board_snapshot, memory, words, builder, &[])
}

// the same graph without the words unknown (each as tiles, unblanked), so that
// no play on it forms one, as its main word or across: a lexicon of the words
// a player knows, for a sim's rollouts to play that player by
pub fn pruned_bytes_without<'b, N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    memory: Option<&endgame::MemoryLimit>,
    words: &mut Vec<bites::Bites>,
    builder: &'b mut build::Builder,
    unknown: &[bites::Bites],
) -> error::Returns<Option<&'b [u8]>> {
    let mut part = PrunePart::begin();
    let into = (words, &mut *builder);
    let made = prune_on(
        move_generator,
        board_snapshot,
        memory,
        into,
        unknown,
        (&mut part, None),
    )?;
    Ok(match made {
        Pruned::Built => Some(builder.built()),
        Pruned::Paused | Pruned::Refused => None,
    })
}

// how far a prune in parts is
pub struct PrunePart {
    words: movegen::WordsPart,
    found: bool, // every word
    build: build::BuildPart,
}

impl PrunePart {
    pub fn begin() -> Self {
        Self {
            words: movegen::WordsPart::begin(),
            found: false,
            build: build::BuildPart::begin(),
        }
    }

    // whether every word is found
    #[inline(always)]
    pub fn found(&self) -> bool {
        self.found
    }

    // about how much of it is done, from 0 to 1
    pub fn walked(&self) -> f64 {
        (self.words.walked() + self.build.walked()) / 2.0
    }
}

pub enum Pruned {
    Paused,
    Refused, // the memory has not room
    Built,   // builder.built() gives the bytes
}

// pruned_bytes_without in parts, each going on from part till told to pause:
// with the same generator, board, words, and builder each time, and nothing
// else generated or built with them between
pub fn prune_on<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    memory: Option<&endgame::MemoryLimit>,
    (words, builder): (&mut Vec<bites::Bites>, &mut build::Builder),
    unknown: &[bites::Bites],
    (part, pause): (&mut PrunePart, Option<infer::Pause<'_>>),
) -> error::Returns<Pruned> {
    let from = (&mut *part, pause);
    match words_on(move_generator, board_snapshot, memory, words, unknown, from)? {
        Pruned::Built => build_on(
            board_snapshot.game_config,
            memory,
            (words, builder),
            (part, pause),
        ),
        stopped => Ok(stopped),
    }
}

// prune_on's words alone, Built once all are found
pub fn words_on<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    memory: Option<&endgame::MemoryLimit>,
    words: &mut Vec<bites::Bites>,
    unknown: &[bites::Bites],
    (part, pause): (&mut PrunePart, Option<infer::Pause<'_>>),
) -> error::Returns<Pruned> {
    if !part.found {
        if part.words.is_new() {
            words.clear();
        }
        let mut refused = false;
        let from = (&mut part.words, pause);
        let found = move_generator.gen_remaining_words_on(board_snapshot, memory, from, |word| {
            if unknown.iter().any(|unknown| unknown[..] == *word) {
                return;
            }
            // a word too long to be held in its Bites takes its tiles' bytes
            // too
            refused = refused
                || endgame::room_in(memory, words, 1).is_err()
                || (word.len() >= std::mem::size_of::<bites::Bites>()
                    && memory.is_some_and(|memory| !memory.has_room(word.len())));
            if !refused {
                words.push(word.into());
            }
        });
        part.found = match found {
            Err(e) if e.is::<endgame::Refused>() => return Ok(Pruned::Refused),
            found => found?,
        };
        if refused {
            return Ok(Pruned::Refused);
        }
        if !part.found {
            return Ok(Pruned::Paused);
        }
    }
    Ok(Pruned::Built)
}

// prune_on's build alone, of the words words_on found
pub fn build_on(
    game_config: &game_config::GameConfig,
    memory: Option<&endgame::MemoryLimit>,
    (words, builder): (&[bites::Bites], &mut build::Builder),
    (part, pause): (&mut PrunePart, Option<infer::Pause<'_>>),
) -> error::Returns<Pruned> {
    let from = (&mut part.build, pause);
    match builder.build_for_game_on(game_config, words, memory, from) {
        Ok(true) => Ok(Pruned::Built),
        Ok(false) => Ok(Pruned::Paused),
        Err(e) if e.is::<endgame::Refused>() => Ok(Pruned::Refused),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::klv;

    // on boards of every bag, the bag the board leaves once each player holds
    // a full rack, and whether a blank is still off it, decide as a sim's own
    // decision does, the uses its threads, none counting as one
    #[test]
    fn a_prune_pays_as_a_sim_decides_for_the_bag_the_board_leaves() {
        let game_config = game_config::make_english_game_config();
        let racks = 2 * usize::from(game_config.rack_size());
        let set = usize::from(game_config.alphabet().num_tiles());
        // a board with tiles on so many squares, none a blank
        let board_with = |on_board: usize| {
            let mut board_tiles = vec![0u8; 15 * 15];
            board_tiles[..on_board].fill(1);
            board_tiles
        };
        for bag in 0..set - racks {
            let board_tiles = board_with(set - racks - bag);
            // with both blanks off the board, as with any blank off it
            let blank_off = |uses: usize| move_picker::late_graph_pays(bag, true, u64::MAX, uses);
            assert_eq!(pays(&game_config, &board_tiles, racks / 2, 0), blank_off(1));
            assert_eq!(pays(&game_config, &board_tiles, racks / 2, 1), blank_off(1));
            assert_eq!(pays(&game_config, &board_tiles, racks / 2, 2), blank_off(2));
        }
        // both blanks on the board
        let mut board_tiles = board_with(set - racks);
        board_tiles[0] = 0x81;
        board_tiles[1] = 0x81;
        assert_eq!(
            pays(&game_config, &board_tiles, racks / 2, 1),
            move_picker::late_graph_pays(0, false, u64::MAX, 1)
        );
    }

    // the words of two or three letters of A, E, and T: an empty board can
    // still take each of them, so its pruned graph is the lexicon's own,
    // unless a limit leaves no room for it
    #[test]
    fn an_empty_boards_pruned_graph_is_the_whole_lexicons() {
        const LETTERS: [u8; 3] = [1, 5, 20];
        let mut words = Vec::<bites::Bites>::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let game_config = game_config::make_english_game_config();
        let bytes = build::build_for_game(&game_config, &words).unwrap();
        let kwg = std::sync::Arc::new(kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&bytes).unwrap());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let vocab = movegen::Vocab::bare(&kwg);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut found, mut builder) = (Vec::new(), build::Builder::default());
        let board_tiles = vec![0u8; 15 * 15];
        let board_snapshot = &movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab, &klv);
        let whole = pruned_bytes(
            &mut move_generator,
            board_snapshot,
            None,
            &mut found,
            &mut builder,
        )
        .unwrap()
        .unwrap();
        assert_eq!(whole, &bytes[..]);
        assert_eq!(found, words);
        fn nothing_held() -> usize {
            0
        }
        let none = endgame::MemoryLimit {
            bytes: 0,
            held: nothing_held,
            reserved: None,
        };
        assert!(
            pruned_bytes(
                &mut move_generator,
                board_snapshot,
                Some(&none),
                &mut found,
                &mut builder,
            )
            .unwrap()
            .is_none()
        );
        // without words a player does not know: the graph of the rest
        let unknown = [words[0].clone(), words[5].clone()];
        let rest = (words.iter())
            .filter(|word| !unknown.contains(word))
            .cloned()
            .collect::<Vec<_>>();
        let want = build::build_for_game(&game_config, &rest).unwrap();
        let known = pruned_bytes_without(
            &mut move_generator,
            board_snapshot,
            None,
            &mut found,
            &mut builder,
            &unknown,
        )
        .unwrap()
        .unwrap();
        assert_eq!(known, &want[..]);
        assert_eq!(found, rest);
    }

    // a prune told to pause wherever it asks makes the graph of one that is
    // not, whatever the rules and the board
    #[test]
    fn a_prune_in_parts_makes_the_graph_of_a_whole_one() {
        let mut words = Vec::<bites::Bites>::new();
        for len in 2..6 {
            for number in 0..5usize.pow(len) {
                let letters = (0..len)
                    .rev()
                    .map(|at| (number / 5usize.pow(at) % 5) as u8 + 1);
                words.push(letters.collect::<Vec<_>>()[..].into());
            }
        }
        // not every string is a word, so that crossings matter
        words.retain(|word| word.iter().map(|&tile| usize::from(tile)).sum::<usize>() % 3 != 0);
        words.sort_unstable();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut boards = vec![vec![0u8; 15 * 15]; 3];
        boards[1][7 * 15 + 5..][..4].copy_from_slice(&[1, 0x82, 4, 5]);
        boards[2][7 * 15 + 5..][..4].copy_from_slice(&[1, 2, 4, 5]);
        for (row, tile) in [(5, 3), (6, 1), (8, 4)] {
            boards[2][row * 15 + 6] = tile;
        }
        for game_config in [
            game_config::make_english_game_config(),
            game_config::make_jumbled_english_game_config(),
            game_config::make_woadwage_english_game_config(),
            game_config::make_jumbled_woadwage_english_game_config(),
        ] {
            let bytes = build::build_for_game(&game_config, &words).unwrap();
            let kwg = std::sync::Arc::new(kwg::Kwg::from_bytes_alloc(&bytes).unwrap());
            let vocab = movegen::Vocab::<kwg::Node24>::bare(&kwg);
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            for board_tiles in &boards {
                let board = &movegen::BoardSnapshot::new(board_tiles, &game_config, &vocab, &klv);
                let (mut found, mut builder) = (Vec::new(), build::Builder::default());
                let whole =
                    pruned_bytes(&mut move_generator, board, None, &mut found, &mut builder)
                        .unwrap()
                        .unwrap()
                        .to_vec();
                let (mut in_parts, mut builder) = (Vec::new(), build::Builder::default());
                let mut part = PrunePart::begin();
                let mut parts = 0;
                loop {
                    let walked = part.walked();
                    let into = (&mut in_parts, &mut builder);
                    let on = (&mut part, Some(&(|| true) as infer::Pause<'_>));
                    match prune_on(&mut move_generator, board, None, into, &[], on).unwrap() {
                        Pruned::Paused => parts += 1,
                        Pruned::Refused => panic!("refused"),
                        Pruned::Built => break,
                    }
                    assert!(walked <= part.walked());
                }
                assert!(parts > 100, "{parts}");
                assert_eq!(in_parts, found);
                assert_eq!(builder.built(), whole);
                // told to pause so many times, wherever it is then, and then
                // no more
                for pauses in (1..=parts).step_by(parts / 60) {
                    let mut part = PrunePart::begin();
                    for paused in 0..=pauses {
                        let into = (&mut in_parts, &mut builder);
                        let pause = (paused < pauses).then_some(&(|| true) as infer::Pause<'_>);
                        let on = (&mut part, pause);
                        let told = prune_on(&mut move_generator, board, None, into, &[], on);
                        assert_eq!(matches!(told.unwrap(), Pruned::Built), paused == pauses);
                    }
                    assert_eq!(in_parts, found, "{pauses} of {parts}");
                    assert!(builder.built() == whole, "{pauses} of {parts}");
                }
            }
        }
    }
}
