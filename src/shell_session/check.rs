// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use std::io::Write;
use wolges::{alphabet, error, game_config, woadwage};

impl Session {
    // each word as the game's rules take it: a word of the lexicon (classic),
    // an arrangement of one (jumbled), or each way it reads as a word or two
    // joined (woadwage, and jumbled woadwage with arrangements), a line a word
    pub(super) fn check(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        if args.is_empty() {
            return Err("check WORD...".into());
        }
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

    // each leave's value in the leave values read (by leaves), a line a leave
    pub(super) fn value(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        if args.is_empty() {
            return Err("value TILES...".into());
        }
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
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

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
        assert!(session.check(&[], &mut Vec::new()).is_err());
        run(&mut session, "klv -").unwrap();
        let mut out = Vec::new();
        session.value(&["AE".to_string()], &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "AE: 0\n");
        assert!(session.value(&[], &mut Vec::new()).is_err());
    }
}
