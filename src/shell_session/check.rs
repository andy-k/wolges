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
            let word = |range: std::ops::Range<usize>| -> String {
                (tiles[range].iter())
                    .map(|&tile| alphabet.of_board(tile).unwrap_or("?"))
                    .collect()
            };
            write!(out, "{}:", word(0..tiles.len()))?;
            if readings.is_empty() {
                write!(out, " no")?;
            }
            for first in readings {
                if first == tiles.len() {
                    write!(out, " yes")?;
                } else {
                    write!(out, " {}+{}", word(0..first), word(first..tiles.len()))?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::session;

    // the test lexicon's words
    #[test]
    fn check_reads_the_lexicon() {
        let mut session = session();
        let mut out = Vec::new();
        session
            .check(&["AET".to_string(), "TEA".to_string()], &mut out)
            .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(session.check(&[], &mut Vec::new()).is_err());
    }
}
