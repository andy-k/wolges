// Copyright (C) 2020-2026 Andy Kurnia.

use super::{KlvRead, Session, commands, no_leaves, rack_source};
use crate::error;
use crate::game_kind::{Arms, GameKind};

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // evict kwg FILE: a word graph read before forgotten, with the shell's
    // shares of what was built of it: its vocabs, its endgame solvers, its
    // letters' runs, an ended sim's driver, the last threats question that
    // walks it, and the last endgame of it; its memory goes once nothing holds
    // a share, the one in use going when another is read. evict klv of a file
    // (and its racks file, if given): leaves read so before the same, with an
    // ended sim's driver; none (-) stays, as the rules fall back to it. Read
    // again, either is as if never read
    pub(super) fn evict_command(&mut self, what: &commands::Evict) -> error::Returns<()> {
        self.inferred_steps.clear();
        match what {
            commands::Evict::Kwg { file } => self.evict_lexicon(file),
            commands::Evict::Klv {
                file,
                racks,
                racks_build,
            } => self.evict_leaves((file.clone(), rack_source(racks, *racks_build))),
        }
    }

    fn evict_lexicon(&mut self, path: &std::path::Path) -> error::Returns<()> {
        let kwg = (self.kwgs_read.remove(path))
            .ok_or_else(|| format!("{} was not read", error::ShellWord(path)))?;
        if self.kwg.as_ref().is_some_and(|(using, _, _)| using == path) {
            return Ok(());
        }
        self.endgame_solvers.remove(path);
        self.players_endgame_solvers.remove(path);
        self.vocabs_built.get_mut().remove(path);
        // the graph read, and those made of it for rules that needed another
        // kind (use_kwg)
        let made = [false, true]
            .map(|alphagrams| self.graphs_made.remove(&(path.to_path_buf(), alphagrams)));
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

    fn evict_leaves(&mut self, read_as: KlvRead) -> error::Returns<()> {
        if read_as == no_leaves() {
            return Ok(());
        }
        let klv = (self.klvs_read.remove(&read_as))
            .ok_or_else(|| format!("{} was not read", error::ShellWord(&read_as.0)))?;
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, small_bag_session};

    // a lexicon read, played and weighed threats with, then left, is
    // forgotten, and with the shell's shares of what was built of it gone, so
    // is its memory, while the lexicon in use plays on as before; the one in
    // use, forgotten, is held until another is used; leaves the same; none
    // stays; one never read is not known
    #[test]
    fn evict_forgets_a_lexicon_or_leaves_and_gives_back_their_memory() {
        let mut session = small_bag_session();
        let (tiny, _, in_use) = session.kwg.clone().unwrap();
        assert!(run(&mut session, "evict kwg nowhere").is_err());
        assert!(run(&mut session, "evict klv nowhere").is_err());
        run(&mut session, "evict klv -").unwrap();
        assert!(session.klvs_read.contains_key(&super::no_leaves()));
        let other = std::sync::Arc::new(super::super::tests::tiny_lexicon());
        let other_gone = std::sync::Arc::downgrade(&other);
        session.kwgs_read.insert("other".into(), other.clone());
        session.use_kwg("other", other).unwrap();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "threats --count 1"] {
            run(&mut session, line).unwrap();
        }
        session.use_kwg(&tiny, in_use.clone()).unwrap();
        let kept = session.kept_leaves().unwrap();
        assert!(session.threats.is_some());
        run(&mut session, "evict kwg other").unwrap();
        assert!(
            !session
                .kwgs_read
                .contains_key(std::path::Path::new("other"))
        );
        assert!(session.threats.is_none());
        assert!(other_gone.upgrade().is_none());
        assert_eq!(session.kept_leaves().unwrap(), kept);
        // the one in use, held while it is
        session.kwgs_read.insert(tiny.clone(), in_use);
        run(
            &mut session,
            &format!("evict kwg {}", tiny.to_str().unwrap()),
        )
        .unwrap();
        assert!(!session.kwgs_read.contains_key(&tiny));
        assert_eq!(session.kept_leaves().unwrap(), kept);
        let none = crate::klv::Klv::<crate::kwg::Node24>::empty().unwrap();
        let read = std::sync::Arc::new(none);
        let read_gone = std::sync::Arc::downgrade(&read);
        session
            .klvs_read
            .insert(("held".into(), None), read.clone());
        session.use_klv(read);
        session.kept_leaves().unwrap();
        session.use_klv(session.klvs_read[&super::no_leaves()].clone());
        run(&mut session, "evict klv held").unwrap();
        assert!(!session.klvs_read.contains_key(&("held".into(), None)));
        session.kept_leaves().unwrap();
        assert!(read_gone.upgrade().is_none());
    }
}
