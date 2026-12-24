// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use std::io::Write;
use wolges::{alphabet, error, game_config, win_pct, woadwage, word_anagrams};

impl Session {
    // each word as the game's rules take it: a word of the lexicon (classic),
    // an arrangement of one (jumbled), or each way it reads as a word or two
    // joined (woadwage, and jumbled woadwage with arrangements), a line a word
    pub(super) fn check(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        let graph = self.kwg()?;
        let alphabet = self.game_config.alphabet();
        let reader = alphabet::AlphabetReader::new_for_words(alphabet);
        let rules = self.game_config.game_rules();
        let mut tiles = Vec::new();
        for arg in args {
            reader.set_word(arg, &mut tiles)?;
            // a blank stands for its letter
            for tile in tiles.iter_mut() {
                *tile &= 0x7f;
            }
            let readings = match rules {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                    woadwage::partitionings(graph, &tiles)
                }
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                    woadwage::jumbled_partitionings(graph, &tiles)
                }
            };
            // one-word rules take the word whole only
            let one_word = matches!(
                rules,
                game_config::GameRules::Classic | game_config::GameRules::Jumbled
            );
            let readings = (readings.into_iter())
                .filter(|&first| !one_word || first == tiles.len())
                .collect::<Vec<_>>();
            let word = |range: std::ops::Range<usize>| -> error::Returns<String> {
                Ok((tiles[range].iter())
                    .map(|&tile| alphabet.of_board(tile))
                    .collect::<Option<String>>()
                    .ok_or("a tile has no name")?)
            };
            write!(out, "{}:", word(0..tiles.len())?)?;
            if readings.is_empty() {
                write!(out, " no")?;
            }
            for first in readings {
                if first == tiles.len() {
                    write!(out, " yes")?;
                } else {
                    write!(out, " {}+{}", word(0..first)?, word(first..tiles.len())?)?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    }

    // the side to move's win% at each spread (in points) with these tiles in
    // the bag and on its rack and the other's: from the table in the file if
    // it has the row, else from the sigmoid, a line a spread saying which
    pub(super) fn winpct(
        &mut self,
        (spread, changed): (i32, Option<i32>),
        counts: (usize, usize, usize),
        table: Option<&std::path::Path>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let table = match table {
            Some(path) => Some(win_pct::WinPctTable::from_csv(std::fs::File::open(path)?)?),
            None => None,
        };
        win_pct::say(out, table.as_ref(), (spread, changed), counts)?;
        Ok(())
    }

    // winpct for the position shown: the spread and the tiles counted from the
    // game, the table the file's, else the side to move's bot's if it has one
    pub(super) fn winpct_here(
        &mut self,
        changed: Option<i32>,
        table: Option<&std::path::Path>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let turn = self.state.turn as usize;
        let [_, _] = &self.state.players[..] else {
            return Err("winpct-here: the table is for two players".into());
        };
        let (mover, other) = (&self.state.players[turn], &self.state.players[1 - turn]);
        let spread = mover.score.descaled().raw() - other.score.descaled().raw();
        let counts = (self.state.bag.len(), mover.rack.len(), other.rack.len());
        let read = match table {
            Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
                std::fs::File::open(path)?,
            )?)),
            None => match &self.players[turn] {
                super::PlayerKind::Bot(bot) => bot.files.0.clone(),
                _ => None,
            },
        };
        win_pct::say(out, read.as_deref(), (spread, changed), counts)?;
        Ok(())
    }

    // each leave's value in the leave values read (by leaves), a line a leave
    pub(super) fn value(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        let alphabet = self.game_config.alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let mut tiles = Vec::new();
        let mut tally = vec![0u8; alphabet.len() as usize];
        for arg in args {
            reader.set_word(arg, &mut tiles)?;
            tally.iter_mut().for_each(|count| *count = 0);
            for &tile in &tiles {
                let count = tally.get_mut(tile as usize).ok_or("no such tile")?;
                *count = count.checked_add(1).ok_or("too many tiles")?;
            }
            let leave = (tiles.iter())
                .map(|&tile| alphabet.of_rack(tile))
                .collect::<Option<String>>()
                .ok_or("a tile has no name")?;
            writeln!(out, "{leave}: {}", self.klv.leave_value_from_tally(&tally))?;
        }
        Ok(())
    }

    // each rack, then a line a leave of the leave values read that mode takes
    // of its tiles, with its value, best first (none if there are none)
    pub(super) fn value_leaves(
        &mut self,
        args: &[String],
        mode: &word_anagrams::Mode,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let empty = (
            Vec::new(),
            word_anagrams::Walker::empty(),
            Vec::new(),
            Vec::new(),
        );
        let mut kept = std::mem::replace(&mut self.leaves_kept, empty);
        let listed = self.value_leaves_with(args, mode, &mut kept, out);
        self.leaves_kept = kept;
        listed
    }

    fn value_leaves_with(
        &self,
        args: &[String],
        mode: &word_anagrams::Mode,
        (rack, walker, tiles, leaves): &mut super::LeavesKept,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let alphabet = self.game_config.alphabet();
        for arg in args {
            self.readers.racks.set_word(arg, rack)?;
            tiles.clear();
            leaves.clear();
            walker.walk_leaves(&self.klv, rack, mode, &mut |leave, idx| {
                let start = tiles.len();
                tiles.extend_from_slice(leave);
                leaves.push((idx, start..tiles.len()));
                Ok(())
            })?;
            for &tile in rack.iter() {
                out.write_all(
                    alphabet
                        .of_rack(tile)
                        .ok_or("a tile has no name")?
                        .as_bytes(),
                )?;
            }
            out.write_all(if leaves.is_empty() {
                b": none
"
            } else {
                b":
"
            })?;
            leaves.sort_unstable_by_key(|(idx, _)| (std::cmp::Reverse(self.klv.leave(*idx)), *idx));
            for (idx, range) in leaves.iter() {
                out.write_all(b"  ")?;
                for &tile in &tiles[range.clone()] {
                    out.write_all(
                        alphabet
                            .of_rack(tile)
                            .ok_or("a tile has no name")?
                            .as_bytes(),
                    )?;
                }
                writeln!(out, ": {}", self.klv.leave(*idx))?;
            }
        }
        Ok(())
    }

    // each rack, then the words of the lexicon the rules play by that mode
    // takes of its tiles, a line a rack (none if there are none)
    pub(super) fn anagram(
        &mut self,
        args: &[String],
        mode: &word_anagrams::Mode,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let empty = (Vec::new(), word_anagrams::Walker::empty());
        let (mut rack, mut walker) = std::mem::replace(&mut self.anagram_kept, empty);
        let listed = self.anagram_with(args, mode, &mut rack, &mut walker, out);
        self.anagram_kept = (rack, walker);
        listed
    }

    fn anagram_with(
        &self,
        args: &[String],
        mode: &word_anagrams::Mode,
        rack: &mut Vec<u8>,
        walker: &mut word_anagrams::Walker,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let graph = self.kwg()?;
        let alphabet = self.game_config.alphabet();
        for arg in args {
            self.readers.typed_tiles(arg, rack)?;
            for &tile in rack.iter() {
                out.write_all(
                    alphabet
                        .of_rack(tile)
                        .ok_or("a tile has no name")?
                        .as_bytes(),
                )?;
            }
            out.write_all(b":")?;
            let mut none = true;
            walker.walk(graph, rack, mode, &mut |word| {
                none = false;
                out.write_all(b" ")?;
                for &tile in word {
                    out.write_all(
                        alphabet
                            .of_board(tile)
                            .ok_or("a tile has no name")?
                            .as_bytes(),
                    )?;
                }
                Ok(())
            })?;
            if none {
                out.write_all(b" none")?;
            }
            writeln!(out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};
    use wolges::word_anagrams::Mode;

    // the test lexicon's words, and the empty leave table's values
    #[test]
    fn check_and_value_read_the_lexicon_and_the_leaves() {
        let mut session = session();
        let mut out = Vec::new();
        session
            .check(&["AET".to_string(), "TEA".to_string()], &mut out)
            .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.lines().count(), 2);
        run(&mut session, "klv -").unwrap();
        let mut out = Vec::new();
        session.value(&["AE".to_string()], &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "AE: 0\n");
    }

    fn anagrams(session: &mut super::Session, racks: &[&str], mode: &Mode) -> String {
        let racks = racks
            .iter()
            .map(|rack| rack.to_string())
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        session.anagram(&racks, mode, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    // the test lexicon's words of each rack, then its alphagrams under jumbled
    // rules
    #[test]
    fn anagram_lists_each_racks_words() {
        let mut session = session();
        assert_eq!(
            anagrams(&mut session, &["TEA", "a?", "QZ"], &Mode::Exact),
            "TEA: AET ATE EAT ETA TAE TEA\nA?: AA AE AT EA TA\nQZ: none\n"
        );
        assert_eq!(anagrams(&mut session, &["AT"], &Mode::Sub), "AT: AT TA\n");
        assert_eq!(
            anagrams(&mut session, &["TT"], &Mode::Super),
            "TT: ATT ETT TAT TET TT TTA TTE TTT\n"
        );
        run(&mut session, "anagram+ TT TA").unwrap();
        run(&mut session, "preset english --rules jumbled").unwrap();
        assert_eq!(anagrams(&mut session, &["TEA"], &Mode::Exact), "TEA: AET\n");
    }

    fn listed(session: &mut super::Session, racks: &[&str], mode: &Mode) -> String {
        let racks = (racks.iter())
            .map(|rack| rack.to_string())
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        session.value_leaves(&racks, mode, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    // the leaves a rack keeps and the leaves holding it, by their values
    #[test]
    fn value_lists_each_racks_leaves_best_first() {
        use wolges::{bites, build, klv, kwg};
        let valued: [(&[u8], f32); 5] = [
            (&[0], 25.0),
            (&[1], 1.5),
            (&[1, 5], 3.25),
            (&[5], 2.0),
            (&[5, 5], -1.0),
        ];
        let leaves = (valued.iter())
            .map(|&(leave, _)| leave.into())
            .collect::<Vec<bites::Bites>>();
        let graph = build::build_big(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &leaves,
        )
        .unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((graph.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&graph);
        bytes.extend_from_slice(&(valued.len() as u32).to_le_bytes());
        for &(_, value) in &valued {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut session = session();
        session.klv =
            std::sync::Arc::new(klv::Klv::<kwg::Node24>::from_bytes_alloc(&bytes).unwrap());
        assert_eq!(
            listed(&mut session, &["AE?"], &Mode::Sub),
            "AE?:\n  ?: 25\n  AE: 3.25\n  E: 2\n  A: 1.5\n"
        );
        assert_eq!(
            listed(&mut session, &["E", "Z"], &Mode::Super),
            "E:\n  AE: 3.25\n  E: 2\n  EE: -1\nZ: none\n"
        );
        run(&mut session, "value- AE").unwrap();
        run(&mut session, "value+ EE").unwrap();
    }
}
