// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use wolges::{error, opponent};

// what a command is told of the opponent's rack: the tiles known to be on it,
// and the leaves they may have kept with their weights; each none where it is
// not told
pub(super) struct Told {
    pub(super) known: Option<Vec<u8>>,
    pub(super) kept: Option<Vec<(Vec<u8>, f64)>>,
}

impl Told {
    pub(super) fn new() -> Self {
        Self {
            known: None,
            kept: None,
        }
    }
}

pub(super) const TOLD: &str =
    "known TILES, or kept LEAVE WEIGHT [LEAVE WEIGHT ...] last (- for no tiles)";

impl Session {
    // an option at the start of words telling what is known of the opponent's
    // rack, read into told: known TILES, or kept LEAVE WEIGHT ..., whose pairs
    // run to the end of the line; how many words it took, none where words
    // start with no such option. Each is told once
    pub(super) fn read_told(&self, words: &[String], told: &mut Told) -> error::Returns<usize> {
        let reader = &self.readers.racks;
        let tiles_of = |text: &str| -> error::Returns<Vec<u8>> {
            let mut tiles = Vec::new();
            if text != "-" {
                reader.set_word(text, &mut tiles)?;
            }
            Ok(tiles)
        };
        match words {
            [known, tiles, ..] if known == "known" && told.known.is_none() => {
                told.known = Some(tiles_of(tiles)?);
                Ok(2)
            }
            [kept, pairs @ ..] if kept == "kept" && told.kept.is_none() => {
                let (pairs, []) = pairs.as_chunks::<2>() else {
                    return Err(TOLD.into());
                };
                if pairs.is_empty() {
                    return Err(TOLD.into());
                }
                let mut leaves = Vec::with_capacity(pairs.len());
                for [leave, weight] in pairs {
                    let weight = weight.parse::<f64>().map_err(|_| TOLD)?;
                    leaves.push((tiles_of(leave)?, weight));
                }
                told.kept = Some(leaves);
                Ok(words.len())
            }
            _ => Ok(0),
        }
    }

    // what the opponent of the side to move may hold, as reply weighs it: the
    // tiles known to be on their rack (as told, else as a seat given holds
    // them), and the leaves they may have kept (as told, else the inference of
    // their last moves): the leaves holding the known tiles, else the known
    // tiles alone; with nothing told and no tiles known, the inference's
    // leaves as they are
    pub(super) fn reply_leaves(&mut self, told: Told) -> error::Returns<Vec<(Vec<u8>, f64)>> {
        let next = (self.state.turn as usize + 1) % self.seats.len();
        let known = match told.known {
            Some(known) => known,
            None if self.racks_given[next] => self.state.players[next].rack.clone(),
            None => Vec::new(),
        };
        let kept = match told.kept {
            Some(kept) => kept,
            None if known.is_empty() => return self.kept_leaves(),
            None => self.kept_leaves()?,
        };
        let unseen = &mut self.infer_scratch.unseen;
        (self.game_config).tiles_off_board_into(&self.state.board_tiles, unseen)?;
        (self.game_config).take_rack(unseen, &self.state.current_player().rack)?;
        let opponent_rack = (self.game_config.rack_size() as usize)
            .min(unseen.iter().map(|&count| count as usize).sum());
        opponent::kept_leaves_of(known, kept, opponent_rack, unseen)
    }

    // reply N [known TILES] [kept LEAVE WEIGHT ...]: the side to move's N best
    // moves, each with the opponent's best reply over the racks they may hold,
    // as told (reply_leaves)
    pub(super) fn reply_command(&mut self, args: &[String]) -> error::Returns<()> {
        let usage = || format!("reply N [{TOLD}]");
        let Some((n, mut rest)) = args.split_first() else {
            return Err(usage().into());
        };
        let n = n.parse::<usize>().map_err(|_| usage())?;
        let mut told = Told::new();
        while !rest.is_empty() {
            let taken = self.read_told(rest, &mut told)?;
            if taken == 0 {
                return Err(usage().into());
            }
            rest = &rest[taken..];
        }
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let kept = self.reply_leaves(told)?;
        self.best_replies(n, &kept)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};
    use super::Told;

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(String::from).collect()
    }

    // the leaves reply weighs for what it is told of the opponent's rack
    fn leaves(
        session: &mut super::Session,
        line: &str,
    ) -> wolges::error::Returns<Vec<(Vec<u8>, f64)>> {
        let (mut told, words) = (Told::new(), words(line));
        let mut rest = &words[..];
        while !rest.is_empty() {
            let taken = session.read_told(rest, &mut told)?;
            if taken == 0 {
                return Err("not told".into());
            }
            rest = &rest[taken..];
        }
        session.reply_leaves(told)
    }

    fn played(first: &str) -> super::Session {
        let mut session = session();
        for line in [first, "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        session
    }

    // the opponent known to hold an E, as told or as a seat given holds it:
    // each leave weighed holds it, if any of the inference's does, else the E
    // alone
    #[test]
    fn reply_weighs_the_leaves_holding_the_tiles_known() {
        let mut session = played("player 1 human");
        let e = 5u8;
        for (leave, _) in leaves(&mut session, "known E").unwrap() {
            assert!(leave.contains(&e), "{leave:?}");
        }
        assert!(leaves(&mut session, "known QQQ").is_err());
        assert!(leaves(&mut session, "known").is_err());
        run(&mut session, "reply 1 known E").unwrap();
        let mut given = played("player 1 given");
        run(&mut given, "rack 1 E").unwrap();
        for (leave, _) in leaves(&mut given, "").unwrap() {
            assert!(leave.contains(&e), "{leave:?}");
        }
    }

    // the leaves told as kept weigh as told, but for those not holding the
    // tiles known (the known tiles alone where none does); the pairs run to
    // the line's end, whole
    #[test]
    fn reply_weighs_the_leaves_told_as_kept() {
        let mut session = played("player 1 human");
        let (a, e) = (vec![1u8], vec![5u8]);
        assert_eq!(
            leaves(&mut session, "kept A 1 E 3").unwrap(),
            [(a.clone(), 1.0), (e.clone(), 3.0)]
        );
        assert_eq!(
            leaves(&mut session, "known E kept A 1 E 3").unwrap(),
            [(e.clone(), 3.0)]
        );
        assert_eq!(
            leaves(&mut session, "known A kept E 3").unwrap(),
            [(a, 1.0)]
        );
        assert_eq!(
            leaves(&mut session, "kept E 3 - 1").unwrap(),
            [(e, 3.0), (vec![], 1.0)]
        );
        assert!(leaves(&mut session, "kept A 1 E").is_err());
        assert!(leaves(&mut session, "kept A -1").is_err());
        run(&mut session, "reply 1 kept A 1 E 3").unwrap();
        assert!(run(&mut session, "reply 1 kept").is_err());
    }
}
