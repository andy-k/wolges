// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Session, commands, infer_tables_for};
use crate::game_kind::{Arms, GameKind, ScorerOf};
use crate::{error, game_config, infer, movegen};

// a draw's value, prepared once for the side that just drew and asked of any
// draw: the room every draw is valued in, the tally the side drew (asked of
// when no tiles are given), and the tiles a rack generated is written in
pub(super) struct DrawValueHeld {
    room: crate::simmer::DrawValueRoom,
    drawn: Vec<u8>,
    tiles: Vec<u8>,
}

impl DrawValueHeld {
    // the DrawValueHeld holding nothing
    pub(super) fn empty() -> Self {
        Self {
            room: crate::simmer::DrawValueRoom::empty(),
            drawn: Vec::new(),
            tiles: Vec::new(),
        }
    }
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // draw prepare (--kept and --unseen each optional): every draw to kept
    // from the tiles unseen valued on the board shown, each rack by its best
    // play; kept by default the leave of the last move made (the side that
    // just drew), unseen by default what that side could not see: the tiles
    // off the board less kept and less each other rack the game knows whole.
    // draw of (tiles optional): a draw's value (the tiles the side drew by
    // default) and where it stands among every draw prepared
    pub(super) fn draw_command(&mut self, step: &commands::DrawStep) -> error::Returns<String> {
        match step {
            commands::DrawStep::Prepare { kept, unseen } => {
                self.draw_prepare(kept.as_deref(), unseen.as_deref())
            }
            commands::DrawStep::Of { tiles } => self.draw_of(tiles.as_deref()),
        }
    }

    // the tally of tiles typed, as many letters as the rules' alphabet
    fn typed_tally(&mut self, typed: &str, tally: &mut Vec<u8>) -> error::Returns<()> {
        let letters = self.game_config.alphabet().len() as usize;
        let read = &mut self.play_tiles;
        self.readers.typed_tiles(typed, read)?;
        tally.clear();
        tally.resize(letters, 0);
        for &tile in read.iter() {
            *tally.get_mut(usize::from(tile)).ok_or("no such tile")? += 1;
        }
        Ok(())
    }

    fn draw_prepare(&mut self, kept: Option<&str>, unseen: Option<&str>) -> error::Returns<String> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let letters = self.game_config.alphabet().len() as usize;
        let mut held = self.draw_value.take().unwrap_or_else(DrawValueHeld::empty);
        let (mut kept_tally, mut unseen_tally) = (Vec::new(), Vec::new());
        let last = self.moves_shown.last();
        let mover = last.map(|shown| shown.player);
        held.drawn.clear();
        held.drawn.resize(letters, 0);
        match kept {
            Some(typed) => self.typed_tally(typed, &mut kept_tally)?,
            None => {
                let shown = last.ok_or("no move made: give --kept")?;
                // the rack before the move, less the tiles it placed or threw
                // back; none after an exchange of tiles no one saw
                kept_tally.resize(letters, 0);
                let mut gone = Vec::new();
                if !shown.hidden {
                    for &tile in &shown.racks[shown.player] {
                        kept_tally[usize::from(tile)] += 1;
                    }
                    match &shown.play {
                        movegen::Play::Exchange { tiles } => gone.extend_from_slice(tiles),
                        play => crate::inferred::placed_tiles_of::<ScorerOf<K>>(play, &mut gone),
                    }
                }
                for &tile in &gone {
                    let count = &mut kept_tally[usize::from(tile)];
                    *count = count
                        .checked_sub(1)
                        .ok_or("the move's tiles are not on its rack")?;
                }
                // the tiles it drew: its rack now, less what it kept
                for &tile in &self.state.players[shown.player].rack {
                    held.drawn[usize::from(tile)] += 1;
                }
                for (drawn, &kept) in held.drawn.iter_mut().zip(&kept_tally) {
                    *drawn = drawn.saturating_sub(kept);
                }
            }
        }
        match unseen {
            Some(typed) => self.typed_tally(typed, &mut unseen_tally)?,
            None => {
                let mover = mover.ok_or("no move made: give --unseen")?;
                (self.game_config).tiles_off_board_of::<ScorerOf<K>>(
                    &self.state.board_tiles,
                    &mut unseen_tally,
                )?;
                for (unseen, &kept) in unseen_tally.iter_mut().zip(&kept_tally) {
                    *unseen = unseen
                        .checked_sub(kept)
                        .ok_or("kept: not among the tiles unseen")?;
                }
                for (player, rack) in self.state.players.iter().enumerate() {
                    if player != mover && !self.racks_given[player] {
                        self.game_config.take_rack(&mut unseen_tally, &rack.rack)?;
                    }
                }
            }
        }
        let walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let parts = (&kept_tally[..], &unseen_tally[..]);
        let prepared = if (self.game_config.supports(game_config::Op::Inference)).is_err() {
            infer::draw_value_generated(
                (&mut held.room, &mut held.tiles),
                &mut self.infer_generator,
                board_snapshot,
                parts,
            )
        } else {
            let tables = infer_tables_for::<K::Moves>(
                &mut self.infer_tables,
                &self.game_config,
                &self.klv,
                &self.memory,
            )?;
            infer::draw_value_best(
                tables,
                &mut held.room,
                &mut self.infer_generator,
                board_snapshot,
                parts,
            )
        };
        // a room that failed to prepare is kept for its buffers alone
        let answer = prepared.and_then(|()| {
            let (mean, deviation, ways) = held.room.prepared().ok_or("no draws prepared")?;
            Ok(format!(
                "mean {mean:.2}, sd {deviation:.2}, draws {}\n",
                ways_text(ways)
            ))
        });
        if kept.is_some() {
            held.drawn.clear();
        }
        self.draw_value = Some(held);
        answer
    }

    fn draw_of(&mut self, tiles: Option<&str>) -> error::Returns<String> {
        let held = self
            .draw_value
            .take()
            .ok_or("nothing prepared: draw prepare first")?;
        let answer = (|| {
            let drawn = match tiles {
                Some(typed) => {
                    let mut tally = Vec::new();
                    self.typed_tally(typed, &mut tally)?;
                    held.room.of(&tally)?
                }
                None if held.drawn.is_empty() => return Err("give the tiles drawn".into()),
                None => held.room.of(&held.drawn)?,
            };
            Ok(format!(
                "value {:.2}, vs_average {:+.2}, below {:.4}, equal {:.4}, mean {:.2}, sd {:.2}, draws {}\n",
                drawn.value,
                drawn.vs_average,
                drawn.below,
                drawn.equal,
                drawn.mean,
                drawn.deviation,
                ways_text(drawn.ways),
            ))
        })();
        self.draw_value = Some(held);
        answer
    }
}

// a count of ways: exact where it fits 128 bits, else as a float
fn ways_text(ways: crate::simmer::Ways) -> String {
    match ways {
        crate::simmer::Ways::Exact(ways) => ways.to_string(),
        ways => format!("{:e}", ways.count()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, small_bag_session};
    use super::*;

    // draw prepare values every draw once for the side that just drew; draw of
    // asks any draw of the room, each as a room prepared alone by each rack's
    // generation answers it, the mean and the deviation the same whatever is
    // asked; of before a prepare is refused
    #[test]
    fn a_draw_prepared_once_answers_any_draw_asked() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        assert!(run(&mut session, "draw of").is_err());
        run(&mut session, "draw prepare").unwrap();
        // the leave AETAETE less AT, drawn to from what the mover could not
        // see: the tiles off the board, less the leave and the other rack
        let game_config = session.game_config.clone();
        let letters = game_config.alphabet().len() as usize;
        let mut kept = vec![0u8; letters];
        for tile in [1, 5, 5, 5, 20] {
            kept[tile] += 1;
        }
        let mut unseen = Vec::new();
        let board = session.state.board_tiles.clone();
        game_config
            .tiles_off_board_into(&board, &mut unseen)
            .unwrap();
        for (unseen, &kept) in unseen.iter_mut().zip(&kept) {
            *unseen -= kept;
        }
        let other = session.state.players[1].rack.clone();
        game_config.take_rack(&mut unseen, &other).unwrap();
        let walk = session.walk_vocab().unwrap();
        let klv = session.klv.clone();
        let mut alone = crate::simmer::DrawValueRoom::empty();
        infer::draw_value_generated(
            (&mut alone, &mut Vec::new()),
            &mut movegen::KurniaMoveGenerator::new(&game_config),
            &movegen::BoardSnapshot::new(&board, &game_config, &walk, &klv),
            (&kept, &unseen),
        )
        .unwrap();
        let held = session.draw_value.as_ref().unwrap();
        let drawn = held.drawn.clone();
        assert_eq!(drawn.iter().sum::<u8>(), 2);
        let fields = |v: &crate::simmer::DrawValue| {
            let numbers = (v.value, v.vs_average, v.below, v.equal, v.mean);
            (numbers, v.deviation, v.draws, v.ways.clone().count())
        };
        let first = held.room.of(&drawn).unwrap();
        assert_eq!(fields(&first), fields(&alone.of(&drawn).unwrap()));
        for tiles in ["AE", "EE", "?T", "TA"] {
            if run(&mut session, &format!("draw of {tiles}")).is_err() {
                continue;
            }
            let mut tally = vec![0u8; letters];
            for &tile in session.play_tiles.iter() {
                tally[usize::from(tile)] += 1;
            }
            let held = session.draw_value.as_ref().unwrap();
            let asked = held.room.of(&tally).unwrap();
            assert_eq!(
                fields(&asked),
                fields(&alone.of(&tally).unwrap()),
                "{tiles}"
            );
            assert_eq!((asked.mean, asked.deviation), (first.mean, first.deviation));
        }
        // the drawn tiles by default, as asked by name
        run(&mut session, "draw of").unwrap();
        // a leave given has no drawn tiles to ask of by default; AE draws all
        // four of AEET to fill its rack
        run(&mut session, "draw prepare --kept AE --unseen AEET").unwrap();
        assert!(run(&mut session, "draw of").is_err());
        run(&mut session, "draw of AEET").unwrap();
        assert!(run(&mut session, "draw of ET").is_err());
    }
}
