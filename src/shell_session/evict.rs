// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use wolges::error;

const USAGE: &str = "evict lexicon FILE, or evict leaves FILE [RACKS]";

impl Session {
    // evict lexicon FILE: a lexicon read before forgotten, with the shell's
    // shares of what was built of it: its vocabs, its endgame solvers, its
    // letters' runs, an ended sim's driver, the last threats question that
    // walks it, and the last endgame of it; its memory goes once nothing holds
    // a share, the one in use going when another is read. evict leaves FILE
    // [RACKS]: leaves read so before the same, with an ended sim's driver and
    // the inference tables weighed by them; none (-) stays, as the rules fall
    // back to it. Read again, either is as if never read
    pub(super) fn evict_command(&mut self, args: &[String]) -> error::Returns<()> {
        match args {
            [lexicon, path] if lexicon == "lexicon" => self.evict_lexicon(path),
            [leaves, path] if leaves == "leaves" => self.evict_leaves(path.clone()),
            [leaves, path, racks] if leaves == "leaves" => {
                self.evict_leaves(format!("{path}\n{racks}"))
            }
            _ => Err(USAGE.into()),
        }
    }

    fn evict_lexicon(&mut self, path: &str) -> error::Returns<()> {
        let kwg = (self.kwgs_read.remove(path)).ok_or_else(|| format!("{path} was not read"))?;
        if self.kwg.as_ref().is_some_and(|(using, _, _)| using == path) {
            return Ok(());
        }
        self.endgame_solvers.remove(path);
        self.seats_endgame_solvers.remove(path);
        (self.vocabs_built.get_mut()).retain(|(built_of, _), _| built_of != path);
        // the graph read, and those made of it for rules that needed another
        // kind (use_kwg)
        let made = [false, true]
            .map(|alphagrams| self.graphs_made.remove(&(path.to_string(), alphagrams)));
        let made = made.iter().flatten().map(|(_, kwg)| kwg);
        for graph in std::iter::once(&kwg).chain(made) {
            let addr = std::sync::Arc::as_ptr(graph).addr();
            if (self.sim_kept)
                .as_ref()
                .is_some_and(|(made_for, _)| made_for[1] == addr)
            {
                self.sim_kept = None;
            }
            if (self.kept_endgame.as_ref()).is_some_and(|kept| kept.of.tables[1] == addr) {
                self.kept_endgame = None;
            }
            if (self.threats.as_ref()).is_some_and(|held| held.walks_graph(addr)) {
                self.threats = None;
            }
            self.run_letters_found.remove(&addr);
        }
        Ok(())
    }

    fn evict_leaves(&mut self, read_as: String) -> error::Returns<()> {
        if read_as == "-" {
            return Ok(());
        }
        let klv =
            (self.klvs_read.remove(&read_as)).ok_or_else(|| format!("{read_as} was not read"))?;
        if std::sync::Arc::ptr_eq(&klv, &self.klv) {
            return Ok(());
        }
        let addr = std::sync::Arc::as_ptr(&klv).addr();
        if (self.sim_kept)
            .as_ref()
            .is_some_and(|(made_for, _)| made_for[3] == addr)
        {
            self.sim_kept = None;
        }
        if (self.infer_tables.as_ref()).is_some_and(|(made_for, _)| made_for[1] == addr) {
            self.infer_tables = None;
        }
        if (self.bot_leaves.as_ref()).is_some_and(|(made_for, _)| made_for[1] == addr) {
            self.bot_leaves = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // a lexicon read, played and weighed threats with, then left, is
    // forgotten, and with the shell's shares of what was built of it gone, so
    // is its memory, while the lexicon in use plays on as before; the one in
    // use, forgotten, is held until another is used; leaves the same; none
    // stays; one never read is not known
    #[test]
    fn evict_forgets_a_lexicon_or_leaves_and_gives_back_their_memory() {
        let mut session = session();
        let (tiny, _, in_use) = session.kwg.clone().unwrap();
        assert!(run(&mut session, "evict lexicon nowhere").is_err());
        assert!(run(&mut session, "evict leaves nowhere").is_err());
        assert!(run(&mut session, "evict nothing").is_err());
        run(&mut session, "evict leaves -").unwrap();
        assert!(session.klvs_read.contains_key("-"));
        let other = std::sync::Arc::new(super::super::tests::tiny_lexicon());
        let other_gone = std::sync::Arc::downgrade(&other);
        session.kwgs_read.insert("other".into(), other.clone());
        session.use_kwg("other", other).unwrap();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "threats count 1"] {
            run(&mut session, line).unwrap();
        }
        session.use_kwg(&tiny, in_use.clone()).unwrap();
        let kept = session.kept_leaves().unwrap();
        assert!(session.threats.is_some());
        run(&mut session, "evict lexicon other").unwrap();
        assert!(!session.kwgs_read.contains_key("other"));
        assert!(session.threats.is_none());
        assert!(other_gone.upgrade().is_none());
        assert_eq!(session.kept_leaves().unwrap(), kept);
        // the one in use, held while it is
        session.kwgs_read.insert(tiny.clone(), in_use);
        run(&mut session, &format!("evict lexicon {tiny}")).unwrap();
        assert!(!session.kwgs_read.contains_key(&tiny));
        assert_eq!(session.kept_leaves().unwrap(), kept);
        let none = wolges::klv::Klv::<wolges::kwg::Node24>::empty().unwrap();
        let read = std::sync::Arc::new(none);
        let read_gone = std::sync::Arc::downgrade(&read);
        session.klvs_read.insert("held".into(), read.clone());
        session.klv = read;
        session.kept_leaves().unwrap();
        session.klv = session.klvs_read["-"].clone();
        run(&mut session, "evict leaves held").unwrap();
        assert!(!session.klvs_read.contains_key("held"));
        session.kept_leaves().unwrap();
        assert!(read_gone.upgrade().is_none());
    }
}
