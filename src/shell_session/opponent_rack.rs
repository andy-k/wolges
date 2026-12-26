// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Session, commands};
use crate::game_kind::{Arms, GameKind, ScorerOf};
use crate::{error, infer, opponent};

// what a command is told of the opponent's rack: the tiles known to be on it,
// the leaves they may have kept with their weights, and the inference job
// whose inference they may hold by; each none where it is not told
pub(super) struct Told {
    pub(super) known: Option<Vec<u8>>,
    pub(super) kept: Option<Vec<(Vec<u8>, f64)>>,
    pub(super) inferred: Option<usize>,
}

pub(super) const TOLD: &str = "--known TILES, --inferred N (a job's inference), or --kept LEAVE WEIGHT [LEAVE WEIGHT ...] (- for no tiles)";

// an inference's leaves listed with their weights, or after an exchange the
// whole racks it holds, each with its weight, none weighing 0
fn listed(
    made: &crate::inferred::Inferred,
    leaves: &mut infer::PackedLeaves,
    rack: &mut Vec<u8>,
) -> error::Returns<()> {
    leaves.clear();
    match &made.racks {
        Some(racks) => {
            let mut pushed = Ok(());
            racks.each_rack(|_, counts, weight| {
                if weight > 0.0 && pushed.is_ok() {
                    rack.clear();
                    for (tile, &count) in (0u8..).zip(counts) {
                        rack.extend(std::iter::repeat_n(tile, count as usize));
                    }
                    pushed = leaves.push(rack, weight);
                }
            });
            pushed
        }
        None => {
            for i in 0..made.leaves.len() {
                let weight = made.leaves.weight(i);
                if weight > 0.0 {
                    leaves.push(made.leaves.leave(i), weight)?;
                }
            }
            Ok(())
        }
    }
}

// the leaves listed, packed into leaves
fn packed(listed: &[(Vec<u8>, f64)], leaves: &mut infer::PackedLeaves) -> error::Returns<()> {
    leaves.clear();
    for (leave, weight) in listed {
        leaves.push(leave, *weight)?;
    }
    Ok(())
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // what a command is told of the opponent's rack, read: --known TILES,
    // --inferred N (the inference job N holds), and --kept LEAVE WEIGHT ...,
    // its leaves and weights in pairs
    pub(super) fn read_told(&self, told: &commands::Told) -> error::Returns<Told> {
        let readers = &self.readers;
        let tiles_of = |text: &str| -> error::Returns<Vec<u8>> {
            let mut tiles = Vec::new();
            if text != "-" {
                readers.typed_tiles(text, &mut tiles)?;
            }
            Ok(tiles)
        };
        let kept = match told.kept.as_deref() {
            None => None,
            Some(pairs) => {
                let (pairs, []) = pairs.as_chunks::<2>() else {
                    return Err(TOLD.into());
                };
                let mut leaves = Vec::with_capacity(pairs.len());
                for [leave, weight] in pairs {
                    let weight = weight.parse::<f64>().map_err(|_| TOLD)?;
                    leaves.push((tiles_of(leave)?, weight));
                }
                Some(leaves)
            }
        };
        Ok(Told {
            known: told.known.as_deref().map(tiles_of).transpose()?,
            kept,
            inferred: told.inferred,
        })
    }

    // what the opponent of the side to move may hold, as reply weighs it: the
    // tiles known to be on their rack (as told, else as a player given holds
    // them), and the leaves they may have kept (as told, else the inference of
    // their last moves): the leaves holding the known tiles, else the known
    // tiles alone; with nothing told and no tiles known, the inference's
    // leaves as they are (faced_packed's)
    pub(super) fn reply_leaves(
        &mut self,
        told: Told,
        leaves: &mut infer::PackedLeaves,
    ) -> error::Returns<()> {
        let next = (self.state.turn as usize + 1) % self.players.len();
        let known = match told.known {
            Some(known) => known,
            None if self.racks_given[next] => self.state.players[next].rack.clone(),
            None => Vec::new(),
        };
        if let Some(n) = told.inferred {
            let made = self.inference_of_job(n)?;
            let unseen = &mut self.infer_scratch.unseen;
            (self.game_config)
                .tiles_off_board_of::<ScorerOf<K>>(&self.state.board_tiles, unseen)?;
            (self.game_config).take_rack(unseen, &self.state.current_player().rack)?;
            let opponent_rack = (self.game_config.rack_size() as usize)
                .min(unseen.iter().map(|&count| count as usize).sum());
            let rack = opponent::OpponentRack {
                known,
                kept: told.kept.unwrap_or_default(),
                inferred: Some((Some(n as u32), &made)),
            };
            return match opponent::opponent_leaves(rack, opponent_rack, unseen)? {
                opponent::OpponentLeaves::Listed(listed) => packed(&listed, leaves),
                opponent::OpponentLeaves::Inferred(made) => {
                    listed(&made, leaves, &mut self.infer_scratch.tiles)
                }
            };
        }
        let kept = match told.kept {
            Some(kept) => kept,
            None if known.is_empty() => {
                self.kept_leaves_into(leaves)?;
                self.faced_packed(leaves, None)?;
                return Ok(());
            }
            None => {
                let mut kept = self.kept_leaves()?;
                self.faced_listed(&mut kept)?;
                kept
            }
        };
        let unseen = &mut self.infer_scratch.unseen;
        (self.game_config).tiles_off_board_of::<ScorerOf<K>>(&self.state.board_tiles, unseen)?;
        (self.game_config).take_rack(unseen, &self.state.current_player().rack)?;
        let opponent_rack = (self.game_config.rack_size() as usize)
            .min(unseen.iter().map(|&count| count as usize).sum());
        packed(
            &opponent::kept_leaves_of(known, kept, opponent_rack, unseen)?,
            leaves,
        )
    }

    // reply N [--known TILES] [--inferred N] [--kept LEAVE WEIGHT ...]: the
    // side to move's N best moves, each with the opponent's best reply over
    // the racks they may hold, as told (reply_leaves)
    pub(super) fn reply_command(&mut self, n: usize, told: &commands::Told) -> error::Returns<()> {
        let told = self.read_told(told)?;
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let mut kept = std::mem::take(&mut self.kept_scratch);
        let replied =
            (self.reply_leaves(told, &mut kept)).and_then(|()| self.best_replies(n, &kept));
        self.kept_scratch = kept;
        replied
    }
}

#[cfg(test)]
mod tests {
    use super::super::commands::{Command, Refused, parse};
    use super::super::tests::{run, small_bag_session};

    // the leaves reply weighs for what it is told of the opponent's rack, its
    // flags as reply takes them
    fn leaves(
        session: &mut super::Session,
        flags: &str,
    ) -> crate::error::Returns<Vec<(Vec<u8>, f64)>> {
        let line = format!("reply 1 {flags}");
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let told = match parse(&mut session.commands.lock().unwrap(), &words) {
            Ok(Command::View(super::super::commands::ViewCommand::Reply { told, .. })) => told,
            Ok(_) => return Err("not reply".into()),
            Err(Refused::Help(text) | Refused::Error(text)) => return Err(text.into()),
        };
        let told = session.read_told(&told)?;
        let mut leaves = super::infer::PackedLeaves::new();
        session.reply_leaves(told, &mut leaves)?;
        Ok((0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect())
    }

    fn played(first: &str) -> super::Session {
        let mut session = small_bag_session();
        for line in [first, "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        session
    }

    // the opponent known to hold an E, as told or as a player given holds it:
    // each leave weighed holds it, if any of the inference's does, else the E
    // alone
    #[test]
    fn reply_weighs_the_leaves_holding_the_tiles_known() {
        let mut session = played("player 1 human");
        let e = 5u8;
        for (leave, _) in leaves(&mut session, "--known E").unwrap() {
            assert!(leave.contains(&e), "{leave:?}");
        }
        assert!(leaves(&mut session, "--known QQQ").is_err());
        run(&mut session, "reply 1 --known E").unwrap();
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
            leaves(&mut session, "--kept A 1 E 3").unwrap(),
            [(a.clone(), 1.0), (e.clone(), 3.0)]
        );
        assert_eq!(
            leaves(&mut session, "--known E --kept A 1 E 3").unwrap(),
            [(e.clone(), 3.0)]
        );
        assert_eq!(
            leaves(&mut session, "--known A --kept E 3").unwrap(),
            [(a, 1.0)]
        );
        assert_eq!(
            leaves(&mut session, "--kept E 3 - 1").unwrap(),
            [(e, 3.0), (vec![], 1.0)]
        );
        assert!(leaves(&mut session, "--kept A 1 E").is_err());
        assert!(leaves(&mut session, "--kept A -1").is_err());
        run(&mut session, "reply 1 --kept A 1 E 3").unwrap();
    }

    // an inference job's inference, as inferred N: reply weighs its leaves,
    // and a threats job weighs player 1's replies to a move by it; none for a
    // job that holds none, nor once the job is killed; kept besides it refused
    #[test]
    fn reply_and_threats_take_an_inference_jobs_inference() {
        use super::super::tests::{job_after, run_typed, small_bag_printing};
        let (mut typed, _) = small_bag_printing();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "rack AEETTAE"] {
            run(&mut typed, line).unwrap();
        }
        let m = run_typed(&mut typed, "infer show 1").unwrap();
        job_after(&mut typed, m);
        let made = typed.inference_of_job(m).unwrap();
        let weighed = leaves(&mut typed, &format!("--inferred {m}")).unwrap();
        let positive = (0..made.leaves.len()).filter(|&i| made.leaves.weight(i) > 0.0);
        assert_eq!(weighed.len(), positive.count());
        run(&mut typed, &format!("reply 1 --inferred {m}")).unwrap();
        assert!(leaves(&mut typed, &format!("--inferred {m} --kept A 1")).is_err());
        let n = run_typed(
            &mut typed,
            &format!("threats 9G AT --count 1 --inferred {m}"),
        )
        .unwrap();
        assert!(job_after(&mut typed, n).threats.is_some());
        assert!(leaves(&mut typed, "--inferred 99").is_err());
        typed.kill_job(m).unwrap();
        assert!(leaves(&mut typed, &format!("--inferred {m}")).is_err());
    }

    #[test]
    fn reply_to_a_public_inference_weighs_only_leaves_the_mover_can_face() {
        let mut session = played("player 1 human");
        for line in [
            "rack ??EEEEE",
            "infer public",
            "reply 1",
            "reply 1 --known E",
        ] {
            run(&mut session, line).unwrap();
        }
        let blank = 0u8;
        for (leave, _) in leaves(&mut session, "").unwrap() {
            assert!(!leave.contains(&blank), "{leave:?}");
        }
    }
}
