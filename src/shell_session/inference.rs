// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use wolges::{error, infer};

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
}
