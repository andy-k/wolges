// Copyright (C) 2020-2027 Andy Kurnia.

use super::{error, infer, inferred};

// tiles known to be on the opponent's rack (what names them in a refusal): no
// more than that rack holds, all among the tiles unseen (a count each tile);
// left is the scratch they are counted off in
pub fn check_known(
    what: std::fmt::Arguments<'_>,
    known: &[u8],
    opponent_rack: usize,
    unseen: &[u8],
    left: &mut Vec<u8>,
) -> error::Returns<()> {
    if known.len() > opponent_rack {
        return_error!(format!(
            "{what}: {} {}, but the opponent's rack holds {opponent_rack}",
            known.len(),
            crate::text::plural(&known.len(), "tile", "tiles"),
        ));
    }
    left.clear();
    left.extend_from_slice(unseen);
    for &tile in known {
        match left.get_mut(tile as usize) {
            Some(count) if *count > 0 => *count -= 1,
            _ => return_error!(format!(
                "{what}: [{}] are not all among the tiles unseen",
                error::Joined(known, ", ")
            )),
        }
    }
    Ok(())
}

// whether a leave holds every tile known, as many of each; left is the scratch
// the leave's tiles are taken off in
pub fn holds_known(leave: &[u8], known: &[u8], left: &mut Vec<u8>) -> bool {
    left.clear();
    left.extend_from_slice(leave);
    known
        .iter()
        .all(|tile| match left.iter().position(|t| t == tile) {
            Some(at) => {
                left.swap_remove(at);
                true
            }
            None => false,
        })
}

// the leaves the opponent may hold, each weighted: the tiles known to be on
// their rack (one leave, certain), the leaves they may have kept (as an
// inference lists them), or both (the kept leaves that hold the known tiles,
// else the known tiles alone); each leave checked as known tiles are, each
// weight 0 or more, and the weights summing to a finite number above 0 (a
// leave is drawn from 0 up to their sum)
pub fn kept_leaves_of(
    known: Vec<u8>,
    kept: Vec<(Vec<u8>, f64)>,
    opponent_rack: usize,
    unseen: &[u8],
) -> error::Returns<Vec<(Vec<u8>, f64)>> {
    let mut left = Vec::new();
    if !known.is_empty() {
        check_known(
            format_args!("known"),
            &known,
            opponent_rack,
            unseen,
            &mut left,
        )?;
        if kept.is_empty() {
            return Ok(vec![(known, 1.0)]);
        }
    }
    let mut leaves = Vec::with_capacity(kept.len());
    for (i, (tiles, weight)) in kept.into_iter().enumerate() {
        if weight < 0.0 {
            return_error!(format!("kept[{i}]: weight must be 0 or more"));
        }
        check_known(
            format_args!("kept[{i}]"),
            &tiles,
            opponent_rack,
            unseen,
            &mut left,
        )?;
        if holds_known(&tiles, &known, &mut left) {
            leaves.push((tiles, weight));
        }
    }
    if !known.is_empty() && leaves.iter().all(|(_, weight)| *weight == 0.0) {
        return Ok(vec![(known, 1.0)]);
    }
    let total = leaves.iter().map(|(_, weight)| weight).sum::<f64>();
    if !leaves.is_empty() && !(total > 0.0 && total.is_finite()) {
        return_error!("kept: weights must sum to a finite number above 0".into());
    }
    Ok(leaves)
}

// what the opponent may hold: leaves listed with their weights
// (kept_leaves_of's), or an inference's leaves and, after an exchange, its
// racks, shared with it
pub enum OpponentLeaves {
    Listed(Vec<(Vec<u8>, f64)>),
    Inferred(inferred::Inferred),
}

// what is known of the opponent's rack: tiles known to be on it, leaves they
// may have kept (each with its weight), and an inference (with the number it
// is known by, if it has one, for a refusal), never both of the last two
pub struct OpponentRack<'a> {
    pub known: Vec<u8>,
    pub kept: Vec<(Vec<u8>, f64)>,
    pub inferred: Option<(Option<u32>, &'a inferred::Inferred)>,
}

// what the opponent may hold from what is known of their rack: an inference's
// leaves checked as known tiles are, none of them copied, and its racks
// checked as drawn from these tiles unseen to the opponent's rack's size; with
// known tiles, its leaves or racks that hold them (for racks, a copy of the
// weights with the rest weighing 0), else the known tiles alone
pub fn opponent_leaves(
    OpponentRack {
        known,
        kept,
        inferred,
    }: OpponentRack<'_>,
    opponent_rack: usize,
    unseen: &[u8],
) -> error::Returns<OpponentLeaves> {
    let Some((number, inferred)) = inferred else {
        return Ok(OpponentLeaves::Listed(kept_leaves_of(
            known,
            kept,
            opponent_rack,
            unseen,
        )?));
    };
    if !kept.is_empty() {
        return_error!("kept, inferred: give one or the other".into());
    }
    if let Some(racks) = &inferred.racks
        && (racks.pool() != unseen || racks.rack_size() != opponent_rack)
    {
        return_error!(match number {
            Some(number) => format!(
                "inferred: inference {number}'s racks are of other tiles unseen or another rack's size"
            ),
            None => "inferred: its racks are of other tiles unseen or another rack's size".into(),
        });
    }
    let leaves = &inferred.leaves;
    let mut left = vec![0u8; unseen.len()];
    let known_to_fit = leaves.are_drawn_from(unseen, opponent_rack);
    for i in 0..if known_to_fit { 0 } else { leaves.len() } {
        let leave = leaves.leave(i);
        if leave.len() > opponent_rack {
            return_error!(format!(
                "inferred: leave {i} has {} {}, but the opponent's rack holds {opponent_rack}",
                leave.len(),
                crate::text::plural(&leave.len(), "tile", "tiles")
            ));
        }
        left.copy_from_slice(unseen);
        for &tile in leave {
            match left.get_mut(tile as usize) {
                Some(count) if *count > 0 => *count -= 1,
                _ => return_error!(format!(
                    "inferred: leave {i}, [{}], is not all among the tiles unseen",
                    error::Joined(leave, ", ")
                )),
            }
        }
    }
    if known.is_empty() {
        return Ok(OpponentLeaves::Inferred(inferred::Inferred {
            leaves: inferred.leaves.clone(),
            racks: inferred.racks.clone(),
        }));
    }
    check_known(
        format_args!("known"),
        &known,
        opponent_rack,
        unseen,
        &mut left,
    )?;
    if let Some(racks) = &inferred.racks {
        let mut want = vec![0u8; unseen.len()];
        for &tile in &known {
            want[tile as usize] += 1;
        }
        let mut weights = Vec::new();
        weights.try_reserve_exact(racks.weights().len())?;
        weights.extend_from_slice(racks.weights());
        let mut any = false;
        racks.each_rack(|i, counts, _| {
            if counts.iter().zip(&want).all(|(&have, &need)| have >= need) {
                any = true;
            } else {
                weights[i] = 0.0;
            }
        });
        if !any {
            return Ok(OpponentLeaves::Listed(vec![(known, 1.0)]));
        }
        let held = infer::ExchangeRacks::from_weights(racks.pool(), racks.rack_size(), weights)
            .map_err(|e| format!("inferred: {e}"))?;
        return Ok(OpponentLeaves::Inferred(inferred::Inferred {
            leaves: inferred.leaves.clone(),
            racks: Some(std::sync::Arc::new(held)),
        }));
    }
    let held = (0..leaves.len())
        .filter(|&i| leaves.weight(i) > 0.0 && holds_known(leaves.leave(i), &known, &mut left))
        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
        .collect::<Vec<_>>();
    if held.is_empty() {
        return Ok(OpponentLeaves::Listed(vec![(known, 1.0)]));
    }
    Ok(OpponentLeaves::Listed(held))
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u8 = 1;
    const E: u8 = 5;
    const S: u8 = 19;
    const T: u8 = 20;

    // A, A, E, S, and T unseen
    fn unseen() -> Vec<u8> {
        let mut unseen = vec![0u8; 27];
        for tile in [A, A, E, S, T] {
            unseen[tile as usize] += 1;
        }
        unseen
    }

    #[test]
    fn known_tiles_with_kept_leaves_keep_the_leaves_holding_them() {
        let both = vec![(vec![A, E], 1.0), (vec![S, T], 2.0), (vec![A, S], 3.0)];
        assert_eq!(
            kept_leaves_of(vec![A], both, 7, &unseen()).unwrap(),
            [(vec![A, E], 1.0), (vec![A, S], 3.0)]
        );
        let none = vec![(vec![S, T], 2.0)];
        assert_eq!(
            kept_leaves_of(vec![A], none, 7, &unseen()).unwrap(),
            [(vec![A], 1.0)]
        );
    }

    #[test]
    fn what_the_opponent_cannot_hold_is_refused_by_its_name() {
        let refused = |known: Vec<u8>, kept: Vec<(Vec<u8>, f64)>, rack: usize| {
            kept_leaves_of(known, kept, rack, &unseen())
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            refused(vec![E, E], vec![], 7),
            "known: [5, 5] are not all among the tiles unseen"
        );
        assert_eq!(
            refused(vec![A, E, S], vec![], 2),
            "known: 3 tiles, but the opponent's rack holds 2"
        );
        assert_eq!(
            refused(vec![], vec![(vec![A], -1.0)], 7),
            "kept[0]: weight must be 0 or more"
        );
        assert_eq!(
            refused(vec![], vec![(vec![A], 0.0)], 7),
            "kept: weights must sum to a finite number above 0"
        );
        let none = inferred::Inferred {
            leaves: std::sync::Arc::new(infer::PackedLeaves::new()),
            racks: None,
        };
        let both = OpponentRack {
            known: Vec::new(),
            kept: vec![(vec![A], 1.0)],
            inferred: Some((Some(3), &none)),
        };
        assert_eq!(
            opponent_leaves(both, 7, &unseen())
                .err()
                .unwrap()
                .to_string(),
            "kept, inferred: give one or the other"
        );
    }
}
