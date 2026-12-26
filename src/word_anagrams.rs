// Copyright (C) 2020-2026 Andy Kurnia.

use super::{error, klv, kwg};

// the words of a rack a walk gives: those of some of its tiles (Sub), of all
// of them (Exact), or of all of them and more (Super)
pub enum Mode {
    Sub,
    Exact,
    Super,
}

// a walk's buffers, kept from walk to walk
pub struct Walker {
    tally: [usize; 1 << u8::BITS], // the rack's tiles not yet taken, by tile
    word: Vec<u8>,
    on_path: Vec<bool>, // by node, whether the walk is inside its run
}

// the walk's state, apart from the graph it walks
struct Walk<'a, F: FnMut(&[u8]) -> error::Returns<()>> {
    tally: &'a mut [usize; 1 << u8::BITS],
    word: &'a mut Vec<u8>,
    on_path: &'a mut [bool],
    mode: &'a Mode,
    taken: usize,
    needed: usize, // the rack's tiles a word takes before it is given
    on_word: &'a mut F,
}

// a leave walk's state, apart from the graph it walks
struct LeaveWalk<'a, F: FnMut(&[u8], u32) -> error::Returns<()>> {
    tally: &'a mut [usize; 1 << u8::BITS],
    word: &'a mut Vec<u8>,
    counts: &'a [u32],
    mode: &'a Mode,
    taken: usize,
    needed: usize,
    on_leave: &'a mut F,
}

impl Walker {
    pub fn empty() -> Self {
        Self {
            tally: [0; 1 << u8::BITS],
            word: Vec::new(),
            on_path: Vec::new(),
        }
    }

    // each word of the dawg of kwg that mode takes of the rack's tiles (0 a
    // blank) given to on_word, its tiles the graph's, in the order of the
    // graph's tiles; a tile of the rack is taken before a blank
    pub fn walk<N: kwg::Node, F: FnMut(&[u8]) -> error::Returns<()>>(
        &mut self,
        kwg: &kwg::Kwg<N>,
        rack: &[u8],
        mode: &Mode,
        on_word: &mut F,
    ) -> error::Returns<()> {
        for &tile in rack {
            self.tally[tile as usize] += 1;
        }
        if self.on_path.len() < kwg.0.len() {
            self.on_path.resize(kwg.0.len(), false);
        }
        self.word.clear();
        let initial_idx = kwg.0[0].arc_index() as usize;
        let walked = match initial_idx {
            // an arc of 0 is no list: the graph holds no words there
            0 => Ok(()),
            _ => walk_from(
                kwg,
                &mut Walk {
                    tally: &mut self.tally,
                    word: &mut self.word,
                    on_path: &mut self.on_path,
                    mode,
                    taken: 0,
                    needed: match mode {
                        Mode::Sub => 0,
                        Mode::Exact | Mode::Super => rack.len(),
                    },
                    on_word,
                },
                initial_idx,
            ),
        };
        if walked.is_err() {
            self.tally.fill(0);
            self.on_path.fill(false);
        } else {
            for &tile in rack {
                self.tally[tile as usize] = 0;
            }
        }
        walked
    }

    // each leave of klv that mode takes of the rack's tiles given to on_leave
    // with its index in klv, its tiles the graph's, in the order of the
    // graph's tiles; a blank is a tile of its own
    pub fn walk_leaves<N: kwg::Node, F: FnMut(&[u8], u32) -> error::Returns<()>>(
        &mut self,
        klv: &klv::Klv<N>,
        rack: &[u8],
        mode: &Mode,
        on_leave: &mut F,
    ) -> error::Returns<()> {
        for &tile in rack {
            self.tally[tile as usize] += 1;
        }
        self.word.clear();
        let (kwg, counts) = klv.graph();
        let initial_idx = kwg.0[0].arc_index() as usize;
        let walked = match initial_idx {
            0 => Ok(()),
            _ => walk_leaves_from(
                kwg,
                &mut LeaveWalk {
                    tally: &mut self.tally,
                    word: &mut self.word,
                    counts,
                    mode,
                    taken: 0,
                    needed: match mode {
                        Mode::Sub => 0,
                        Mode::Exact | Mode::Super => rack.len(),
                    },
                    on_leave,
                },
                initial_idx,
            ),
        };
        if walked.is_err() {
            self.tally.fill(0);
        } else {
            for &tile in rack {
                self.tally[tile as usize] = 0;
            }
        }
        walked
    }
}

// the node of the run at first_p of the least tile past prev, if any
#[inline(always)]
fn next_node<N: kwg::Node>(kwg: &kwg::Kwg<N>, first_p: usize, prev: Option<u8>) -> Option<usize> {
    let mut p = first_p;
    let mut next_p = !0usize;
    loop {
        let t = kwg.0[p].tile();
        let after_prev = prev.is_none_or(|prev| t > prev);
        if after_prev && (next_p == !0 || t < kwg.0[next_p].tile()) {
            next_p = p;
        }
        if kwg.0[p].is_end() {
            break;
        }
        p += 1;
    }
    (next_p != !0).then_some(next_p)
}

// the leaves of the run at first_p on, the first of them leave index 0, each
// run's tiles taken in ascending order; the runs the walk is inside wait in a
// list, however long the leave
fn walk_leaves_from<N: kwg::Node, F: FnMut(&[u8], u32) -> error::Returns<()>>(
    kwg: &kwg::Kwg<N>,
    walk: &mut LeaveWalk<'_, F>,
    first_p: usize,
) -> error::Returns<()> {
    struct Inside {
        first_p: usize,
        base: u32,
        tile: Option<u8>, // the last taken of the run's
        taken: bool,      // from the rack
    }
    let run_at = |first_p, base| Inside {
        first_p,
        base,
        tile: None,
        taken: false,
    };
    let mut runs = vec![run_at(first_p, 0)];
    while let Some(run) = runs.last_mut() {
        let Some(next_p) = next_node(kwg, run.first_p, run.tile) else {
            runs.pop();
            if let Some(run) = runs.last() {
                walk.leave(run.tile, run.taken);
            }
            continue;
        };
        let node = kwg.0[next_p];
        let t = node.tile();
        run.tile = Some(t);
        // the leaves of the run before this node, then this node's own
        let idx = run.base + walk.counts[run.first_p] - walk.counts[next_p];
        run.taken = walk.tally[t as usize] > 0;
        match (run.taken, walk.mode) {
            (true, _) => {
                walk.tally[t as usize] -= 1;
                walk.taken += 1;
            }
            (false, Mode::Super) => {}
            (false, Mode::Sub | Mode::Exact) => continue,
        }
        walk.word.push(t);
        if node.accepts() && walk.taken >= walk.needed {
            (walk.on_leave)(walk.word, idx)?;
        }
        if node.arc_index() != 0 {
            let after = idx + u32::from(node.accepts());
            runs.push(run_at(node.arc_index() as usize, after));
        } else {
            walk.leave(run.tile, run.taken);
        }
    }
    Ok(())
}

impl<F: FnMut(&[u8], u32) -> error::Returns<()>> LeaveWalk<'_, F> {
    #[inline(always)]
    fn leave(&mut self, tile: Option<u8>, taken: bool) {
        self.word.pop();
        if let Some(t) = tile.filter(|_| taken) {
            self.tally[t as usize] += 1;
            self.taken -= 1;
        }
    }
}

// the words of the run at first_p on, each run's tiles taken in ascending
// order; the runs the walk is inside wait in a list, however long the word
fn walk_from<N: kwg::Node, F: FnMut(&[u8]) -> error::Returns<()>>(
    kwg: &kwg::Kwg<N>,
    walk: &mut Walk<'_, F>,
    first_p: usize,
) -> error::Returns<()> {
    struct Inside {
        first_p: usize,
        tile: Option<u8>,  // the last taken of the run's
        taken: Option<u8>, // the rack's tile it took
    }
    let mut runs = Vec::new();
    let mut entered = Some(first_p);
    loop {
        if let Some(first_p) = entered.take() {
            // a run entered again before the walk leaves it is a loop
            if walk.on_path[first_p] {
                let looped = format!("the word graph loops back to node {first_p}");
                return Err(looped.into());
            }
            walk.on_path[first_p] = true;
            runs.push(Inside {
                first_p,
                tile: None,
                taken: None,
            });
        }
        let Some(run) = runs.last_mut() else {
            return Ok(());
        };
        let Some(next_p) = next_node(kwg, run.first_p, run.tile) else {
            walk.on_path[run.first_p] = false;
            runs.pop();
            if let Some(run) = runs.last() {
                walk.leave(run.taken);
            }
            continue;
        };
        let node = kwg.0[next_p];
        let t = node.tile();
        run.tile = Some(t);
        // the rack's tile, else a blank, else (Super) none of the rack's
        run.taken = if walk.tally[t as usize] > 0 {
            Some(t)
        } else if walk.tally[0] > 0 {
            Some(0)
        } else {
            None
        };
        match (run.taken, walk.mode) {
            (Some(b), _) => {
                walk.tally[b as usize] -= 1;
                walk.taken += 1;
            }
            (None, Mode::Super) => {}
            (None, Mode::Sub | Mode::Exact) => continue,
        }
        walk.word.push(t);
        if node.accepts() && walk.taken >= walk.needed {
            (walk.on_word)(walk.word)?;
        }
        if node.arc_index() != 0 {
            entered = Some(node.arc_index() as usize);
        } else {
            walk.leave(run.taken);
        }
    }
}

impl<F: FnMut(&[u8]) -> error::Returns<()>> Walk<'_, F> {
    #[inline(always)]
    fn leave(&mut self, taken: Option<u8>) {
        self.word.pop();
        if let Some(b) = taken {
            self.tally[b as usize] += 1;
            self.taken -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // every word of two or three of A, E, and T
    fn tiny() -> kwg::Kwg<kwg::Node24> {
        const LETTERS: [u8; 3] = [1, 5, 20];
        let mut words = Vec::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let bytes = crate::build::build(
            crate::build::BuildContent::DawgOnly,
            crate::build::BuildLayout::Wolges,
            crate::build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap()
    }

    fn walked(
        walker: &mut Walker,
        kwg: &kwg::Kwg<kwg::Node24>,
        rack: &[u8],
        mode: &Mode,
    ) -> String {
        let mut words = String::new();
        walker
            .walk(kwg, rack, mode, &mut |word| {
                words.extend(word.iter().map(|&tile| (b'@' + tile) as char));
                words.push(' ');
                Ok(())
            })
            .unwrap();
        words
    }

    #[test]
    fn walks_exact_sub_and_super_with_a_blank() {
        let kwg = tiny();
        let mut walker = Walker::empty();
        assert_eq!(
            walked(&mut walker, &kwg, &[20, 1, 5], &Mode::Exact),
            "AET ATE EAT ETA TAE TEA "
        );
        assert_eq!(
            walked(&mut walker, &kwg, &[1, 0], &Mode::Exact),
            "AA AE AT EA TA "
        );
        assert_eq!(walked(&mut walker, &kwg, &[1, 20], &Mode::Sub), "AT TA ");
        assert_eq!(
            walked(&mut walker, &kwg, &[5, 20], &Mode::Super),
            "AET ATE EAT EET ET ETA ETE ETT TAE TE TEA TEE TET TTE "
        );
    }

    use std::fmt::Write as _;

    // every leave of up to two of ?, A, and E, each valued at its index
    fn walked_leaves(walker: &mut Walker, rack: &[u8], mode: &Mode) -> String {
        let leaves: [&[u8]; 9] = [
            &[0],
            &[0, 0],
            &[0, 1],
            &[0, 5],
            &[1],
            &[1, 1],
            &[1, 5],
            &[5],
            &[5, 5],
        ];
        let valued = (0..).zip(leaves).map(|(i, leave)| (leave, i as f32));
        let bytes = klv::make_klv2(&valued.collect::<Vec<_>>());
        let klv = klv::kbwg_from_bytes_alloc(bytes).unwrap();
        let mut found = String::new();
        walker
            .walk_leaves(&klv, rack, mode, &mut |leave, idx| {
                for &tile in leave {
                    found.push(if tile == 0 {
                        '?'
                    } else {
                        (b'@' + tile) as char
                    });
                }
                write!(found, "={} ", klv.leave(idx))?;
                Ok(())
            })
            .unwrap();
        found
    }

    #[test]
    fn walks_leaves_exact_sub_and_super_with_a_blank() {
        let mut walker = Walker::empty();
        assert_eq!(walked_leaves(&mut walker, &[1, 0], &Mode::Exact), "?A=2 ");
        assert_eq!(
            walked_leaves(&mut walker, &[5, 1], &Mode::Sub),
            "A=4 AE=6 E=7 "
        );
        assert_eq!(
            walked_leaves(&mut walker, &[0], &Mode::Super),
            "?=0 ??=1 ?A=2 ?E=3 "
        );
    }
}
