// Copyright (C) 2020-2027 Andy Kurnia.

use super::Session;
use crate::game_kind::{Arms, GameKind};
use crate::{error, movegen, prune};
use std::io::Write;

const USAGE: &str = "prune pays USES, or prune FILE [--replace]";

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // prune pays USES: whether a graph of the lexicon pruned for the board
    // shown pays for that many searches on it, as a sim decides for itself;
    // prune FILE: that graph, the lexicon's words the board can still take
    // whatever the racks, written to FILE, a new file (with replace, written
    // over any file FILE) in kbwg's layout, which lexicon reads, within the
    // memory limit
    pub(super) fn prune(
        &mut self,
        (path, replace): (Option<&std::path::Path>, bool),
        uses: Option<usize>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        match (uses, path) {
            (Some(uses), _) => {
                let pays = prune::pays(
                    &self.game_config,
                    &self.state.board_tiles,
                    usize::from(self.game_config.rack_size()),
                    uses,
                );
                writeln!(out, "{}", if pays { "pays" } else { "does not pay" })?;
            }
            (None, Some(path)) => {
                let held_walk = self.walk_vocab()?;
                let board_snapshot = &movegen::BoardSnapshot::new(
                    &self.state.board_tiles,
                    &self.game_config,
                    &held_walk,
                    &self.klvs_read[&super::no_leaves()],
                );
                let (words, builder) = &mut self.pruning;
                let bytes = prune::pruned_bytes(
                    &mut self.move_generator,
                    board_snapshot,
                    self.memory.as_ref(),
                    words,
                    builder,
                )?
                .ok_or("the memory limit leaves no room for the pruned graph")?;
                let path = super::path_to_write(path.into(), replace);
                crate::whole_file::write_whole(&path, replace, |file| Ok(file.write_all(bytes)?))?;
            }
            (None, None) => return Err(USAGE.into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};
    use crate::{fash, kwg, movegen};

    // on the board after AT, the pruned graph written holds what the board can
    // still take, and a move on it generates as on the whole lexicon
    #[test]
    fn prune_writes_the_graph_of_the_words_the_board_can_still_take() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        session.prune((None, false), Some(1), &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "does not pay\n");
        let dir = format!(
            "{}/target/shell-prune-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/pruned.kbwg");
        session
            .prune((Some(path.as_ref()), false), None, &mut Vec::new())
            .unwrap();
        // a second write is refused: the file is new or nothing
        assert!(
            session
                .prune((Some(path.as_ref()), false), None, &mut Vec::new())
                .is_err()
        );
        // with replace, written over
        session
            .prune((Some(path.as_ref()), true), None, &mut Vec::new())
            .unwrap();
        let pruned = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(std::fs::read(&path).unwrap(), true).unwrap(),
        );
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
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
                    rack: &session.state.current_player().rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: 0,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            (move_generator.plays.iter())
                .map(|valued| (valued.play.clone(), valued.equity.raw()))
                .collect::<fash::MyHashSet<_>>()
        };
        let whole = plays(&session.walk_vocab().unwrap());
        assert!(!whole.is_empty());
        assert!(whole == plays(&movegen::Vocab::bare(&pruned)));
    }
}
