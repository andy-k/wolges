// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Session, infer_tables_for};
use std::io::Write;
use wolges::{error, infer, inferred};

// what inferring and showing an inference take, kept from one to the next: the
// leaves of a move taken back with its tiles, the tiles it placed, a leave's
// tiles, the tiles unseen, each tile's chances, the counts they are dealt
// from, and the likeliest leaves' places
pub(super) struct InferScratch {
    pub(super) spare: infer::PackedLeaves,
    pub(super) placed: Vec<u8>,
    pub(super) tiles: Vec<u8>,
    pub(super) unseen: Vec<u8>,
    chances: Vec<(f64, f64)>,
    left: Vec<u8>,
    at: Vec<u32>,
}

impl InferScratch {
    pub(super) fn new() -> Self {
        Self {
            spare: infer::PackedLeaves::new(),
            placed: Vec::new(),
            tiles: Vec::new(),
            unseen: Vec::new(),
            chances: Vec::new(),
            left: Vec::new(),
            at: Vec::new(),
        }
    }
}

impl Session {
    // the inference of the last mover's last move, as the position shown's sim
    // and reply read it (none before the first move), made whole: its leaves'
    // weights summing to 1, and after an exchange the racks its mover may
    // hold; with that mover's seat and the move's place among the moves shown
    pub(super) fn inferred(
        &mut self,
    ) -> error::Returns<Option<((usize, usize), inferred::Inferred)>> {
        let mut leaves = infer::PackedLeaves::new();
        let Some((mover, carried)) = self.infer_last_into(&mut leaves)? else {
            return Ok(None);
        };
        let tables = infer_tables_for(&mut self.infer_tables, &self.game_config, &self.klv)?;
        let made =
            inferred::Inferred::of(tables, leaves, &carried, &[], &mut self.infer_scratch.tiles)?;
        Ok(Some(((mover, self.moves_shown.len() - 1), made)))
    }

    // infer show N: the inference of the position shown, how many leaves it
    // holds, its N likeliest, the likeliest first, and each tile's chance to
    // be held after the move and its draw, beside its chance dealt from the
    // tiles unseen alone, the tiles unseen being those its watcher cannot see:
    // not on the board, nor, but for an annotator's (infer public), on the
    // side to move's rack
    pub(super) fn infer_show(
        &mut self,
        args: &[String],
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let [_, n] = args else {
            return Err("infer show N".into());
        };
        let n = n.parse::<usize>().map_err(|_| "infer show N")?;
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let Some(((seat, at), made)) = self.inferred()? else {
            return Err("no move yet to infer".into());
        };
        self.publish(&made)?;
        let alphabet = self.game_config.alphabet();
        let leaves = &made.leaves;
        write!(
            out,
            "player {}'s move {}: {} leaves",
            seat + 1,
            at + 1,
            leaves.len()
        )?;
        if made.racks.is_some() {
            write!(out, ", and the whole racks they may hold after it")?;
        }
        writeln!(out)?;
        let InferScratch {
            unseen,
            chances,
            left,
            at,
            ..
        } = &mut self.infer_scratch;
        made.likeliest(n, at);
        for (rank, &i) in at.iter().enumerate() {
            let leave = leaves.leave(i as usize);
            write!(
                out,
                "{:>3}. {:>7.3}% ",
                rank + 1,
                100.0 * leaves.weight(i as usize)
            )?;
            match leave {
                [] => writeln!(out, "-")?,
                leave => writeln!(out, "{}", alphabet.fmt_rack(leave))?,
            }
        }
        (self.game_config).tiles_off_board_into(&self.state.board_tiles, unseen)?;
        if !self.public_view {
            (self.game_config).take_rack(unseen, &self.state.current_player().rack)?;
        }
        let num_unseen = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let rack = (self.game_config.rack_size() as usize).min(num_unseen);
        made.tile_chances(unseen, rack, (chances, left));
        for (tile, &(held, prior)) in (0u8..).zip(chances.iter()) {
            if held > 0.0 || prior > 0.0 {
                writeln!(
                    out,
                    "{:>4} held {:>7.3}% prior {:>7.3}%",
                    alphabet.of_rack(tile).unwrap_or("?"),
                    100.0 * held,
                    100.0 * prior
                )?;
            }
        }
        Ok(())
    }

    // an inference this session holds, as its job's (none for a session
    // running no job), for threats and reply to take as inferred N
    fn publish(&self, made: &inferred::Inferred) -> error::Returns<()> {
        if let Some(n) = self.job_number {
            let mut inferences = self.inferences.lock().map_err(|_| "a job failed")?;
            let held = inferred::Inferred {
                leaves: made.leaves.clone(),
                racks: made.racks.clone(),
            };
            inferences.insert(n, held);
        }
        Ok(())
    }

    // the inference job n holds, a share of it, for inferred N
    pub(super) fn inference_of_job(&self, n: usize) -> error::Returns<inferred::Inferred> {
        let inferences = self.inferences.lock().map_err(|_| "a job failed")?;
        let made = inferences.get(&n).ok_or_else(|| {
            format!("job {n} holds no inference: infer show or infer import first")
        })?;
        Ok(inferred::Inferred {
            leaves: made.leaves.clone(),
            racks: made.racks.clone(),
        })
    }

    // infer export with a file name: the inference of the position shown, as
    // infer show has it, its bytes (inferred::Inferred::write_bytes) to that
    // file, a new file
    pub(super) fn infer_export(&mut self, path: &str) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let Some((_, made)) = self.inferred()? else {
            return Err("no move yet to infer".into());
        };
        let bytes = &mut self.infer_scratch.placed;
        bytes.clear();
        made.write_bytes(bytes)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        file.write_all(bytes)?;
        Ok(())
    }

    // infer import with a file name: an inference's bytes, as infer export
    // writes them, read from that file and held, said as how many leaves it
    // holds, and whether the whole racks after an exchange come with them
    pub(super) fn infer_import(&mut self, path: &str, out: &mut impl Write) -> error::Returns<()> {
        let made = inferred::Inferred::from_bytes(&std::fs::read(path)?)?;
        write!(out, "{path}: {} leaves", made.leaves.len())?;
        if made.racks.is_some() {
            write!(out, ", and the whole racks they may hold after it")?;
        }
        writeln!(out)?;
        self.publish(&made)?;
        self.imported = Some(made);
        Ok(())
    }

    // infer fuzz FUZZ: how fast, in points of equity, a rack that could have
    // made a move grows less likely as its best play beats the move by more
    // (infer::FUZZ at first)
    pub(super) fn infer_fuzz_setting(&mut self, args: &[String]) -> error::Returns<()> {
        const USAGE: &str = "infer fuzz FUZZ, FUZZ 0 or more";
        let [_, fuzz] = args else {
            return Err(USAGE.into());
        };
        let fuzz = fuzz.parse::<f64>().map_err(|_| USAGE)?;
        infer::equity_fuzz(fuzz)?;
        self.infer_fuzz = fuzz;
        Ok(())
    }

    // infer passes on|off: whether a pass weighs the racks too, as a placement
    // or an exchange does (off at first)
    pub(super) fn infer_passes_setting(&mut self, args: &[String]) -> error::Returns<()> {
        self.weigh_passes = match args {
            [_, on] if on == "on" => true,
            [_, off] if off == "off" => false,
            _ => return Err("infer passes on, or infer passes off".into()),
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // AT played from AETAETE: at fuzz 0 the inference keeps fewer leaves than
    // at the fuzz a session starts with; a fuzz below 0 is refused
    #[test]
    fn the_inference_weighs_racks_at_the_fuzz_set() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let fuzzed = session.kept_leaves().unwrap().len();
        run(&mut session, "infer fuzz 0").unwrap();
        assert!(session.kept_leaves().unwrap().len() < fuzzed);
        assert!(run(&mut session, "infer fuzz -1").is_err());
        assert!(run(&mut session, "infer fuzz x").is_err());
    }

    // a pass after AT infers no leaves, but with passes on it weighs the racks
    // as any move does
    #[test]
    fn a_pass_weighs_the_racks_with_passes_on() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "play pass"] {
            run(&mut session, line).unwrap();
        }
        assert!(session.kept_leaves().unwrap().is_empty());
        run(&mut session, "infer passes on").unwrap();
        assert!(!session.kept_leaves().unwrap().is_empty());
        run(&mut session, "infer passes off").unwrap();
        assert!(session.kept_leaves().unwrap().is_empty());
        assert!(run(&mut session, "infer passes maybe").is_err());
    }

    // AT taken back: inferred as the play it placed, each leave holding its A
    // and its T as well, back on the rack
    #[test]
    fn a_play_taken_back_is_inferred_with_its_tiles() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "withdraw"] {
            run(&mut session, line).unwrap();
        }
        let leaves = session.kept_leaves().unwrap();
        assert!(!leaves.is_empty());
        for (leave, _) in &leaves {
            assert!(leave.contains(&1) && leave.contains(&20), "{leave:?}");
        }
    }

    // AT's inference as player 2 sees it: how many leaves, the two likeliest
    // with their chances summing to no more than 1, and each tile's chances,
    // the A's among them
    #[test]
    fn infer_show_lists_the_likeliest_leaves_and_each_tiles_chances() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        let args = ["show".to_string(), "2".to_string()];
        session.infer_show(&args, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        let count = session.inferred().unwrap().unwrap().1.leaves.len();
        assert_eq!(lines[0], format!("player 1's move 1: {count} leaves"));
        assert!(
            lines[1].starts_with("  1. ") && lines[2].starts_with("  2. "),
            "{text}"
        );
        assert!(
            lines.iter().any(|line| line.starts_with("   A held")),
            "{text}"
        );
        assert!(run(&mut session, "infer show x").is_err());
        assert!(run(&mut session, "infer show").is_err());
    }

    // AT's inference exported, then imported: the same leaves, with the same
    // weights; a file there already is not written over, and one not an
    // inference's bytes is refused
    #[test]
    fn an_inference_exported_imports_as_it_was() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let path = format!(
            "{}/target/infer-export-{}.bin",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        run(&mut session, &format!("infer export {path}")).unwrap();
        assert!(run(&mut session, &format!("infer export {path}")).is_err());
        let mut out = Vec::new();
        session.infer_import(&path, &mut out).unwrap();
        let made = session.inferred().unwrap().unwrap().1;
        let imported = session.imported.as_ref().unwrap();
        assert_eq!(imported.leaves.len(), made.leaves.len());
        for i in 0..made.leaves.len() {
            assert_eq!(imported.leaves.leave(i), made.leaves.leave(i));
            assert_eq!(imported.leaves.weight(i), made.leaves.weight(i));
        }
        let said = String::from_utf8(out).unwrap();
        assert_eq!(said, format!("{path}: {} leaves\n", made.leaves.len()));
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"not an inference").unwrap();
        assert!(session.infer_import(&path, &mut Vec::new()).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
