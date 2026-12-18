// Copyright (C) 2020-2026 Andy Kurnia.

use super::{error, kwg};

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
}

// the words of the run at first_p on, each run's tiles taken in ascending
// order
fn walk_from<N: kwg::Node, F: FnMut(&[u8]) -> error::Returns<()>>(
    kwg: &kwg::Kwg<N>,
    walk: &mut Walk<'_, F>,
    first_p: usize,
) -> error::Returns<()> {
    // a run entered again before the walk leaves it is a loop
    if walk.on_path[first_p] {
        let looped = format!("the word graph loops back to node {first_p}");
        return Err(looped.into());
    }
    walk.on_path[first_p] = true;
    let mut prev_tile = 0u8;
    let mut took_any = false;
    loop {
        let mut p = first_p;
        let mut next_p = !0usize;
        loop {
            let t = kwg.0[p].tile();
            let after_prev = !took_any || t > prev_tile;
            if after_prev && (next_p == !0 || t < kwg.0[next_p].tile()) {
                next_p = p;
            }
            if kwg.0[p].is_end() {
                break;
            }
            p += 1;
        }
        if next_p == !0 {
            break;
        }
        let node = kwg.0[next_p];
        let t = node.tile();
        prev_tile = t;
        took_any = true;
        // the rack's tile, else a blank, else (Super) none of the rack's
        let taken = if walk.tally[t as usize] > 0 {
            Some(t)
        } else if walk.tally[0] > 0 {
            Some(0)
        } else {
            None
        };
        match (taken, walk.mode) {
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
            walk_from(kwg, walk, node.arc_index() as usize)?;
        }
        walk.word.pop();
        if let Some(b) = taken {
            walk.tally[b as usize] += 1;
            walk.taken -= 1;
        }
    }
    walk.on_path[first_p] = false;
    Ok(())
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
}
