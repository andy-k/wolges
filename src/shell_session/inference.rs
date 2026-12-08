// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use wolges::{error, infer};

// what inferring takes, kept from one inference to the next: the leaves of a
// move taken back with its tiles, the tiles it placed, and a leave's tiles
pub(super) struct InferScratch {
    pub(super) spare: infer::PackedLeaves,
    pub(super) placed: Vec<u8>,
    pub(super) tiles: Vec<u8>,
}

impl InferScratch {
    pub(super) fn new() -> Self {
        Self {
            spare: infer::PackedLeaves::new(),
            placed: Vec::new(),
            tiles: Vec::new(),
        }
    }
}

impl Session {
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
}
