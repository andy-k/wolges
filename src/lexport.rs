// Copyright (C) 2020-2027 Andy Kurnia.

use super::{alphabet, error, fash, kwg};

pub enum MacondoFormat {
    Dawg,
    Gaddag,
}

// Macondo project is at https://github.com/domino14/macondo/.
// This function converts a KWG into a Macondo-compatible gaddag or dawg file.
#[inline(always)]
pub fn to_macondo<'a, N: kwg::Node>(
    kwg: &'a kwg::Kwg<N>,
    alphabet: &'a alphabet::Alphabet,
    lexicon_name: &'a str,
    build_format: MacondoFormat,
) -> error::Returns<Box<[u8]>> {
    let alphabet_len_excluding_blank = alphabet.len() - 1;
    if alphabet_len_excluding_blank >= 0x32 {
        return Err("too many letters for gaddag".into());
    }
    if lexicon_name.len() > 0xff {
        return Err("lexicon name too long".into());
    }
    let mut letter_sets = Default::default();
    let mut nodes = Vec::new();
    let mut node_indexes = vec![0u32; kwg.0.len()];

    // Macondo renumbers tiles by unicode order, and inserts the gaddag marker where '^' would be.
    let mut unicode_sorted_tiles = (0..alphabet.len())
        .map(|tile| {
            (
                tile,
                if tile == 0 {
                    "^"
                } else {
                    alphabet.of_rack(tile).unwrap()
                },
            )
        })
        .collect::<Box<_>>();
    unicode_sorted_tiles.sort_unstable_by(|(a_tile, a_label), (b_tile, b_label)| {
        a_label.cmp(b_label).then_with(|| a_tile.cmp(b_tile))
    });
    let mut tile_mapping = vec![0u8; unicode_sorted_tiles.len()];
    {
        let mut mapped_tile = 0u8;
        for &(tile, _) in unicode_sorted_tiles.iter() {
            tile_mapping[tile as usize] = mapped_tile;
            mapped_tile += u8::from(tile != 0); // branchless
        }
        tile_mapping[0] = 0x32; // Macondo represents gaddag separator as 0x32.
    }

    struct Env<'a, N: kwg::Node> {
        kwg: &'a kwg::Kwg<N>,
        unicode_sorted_tiles: &'a [(u8, &'a str)],
        tile_mapping: &'a [u8],
        node_indexes: &'a mut [u32],
        nodes: &'a mut Vec<u32>,
        letter_sets: &'a mut fash::MyHashMap<u64, u32>,
    }
    let mut env = Env {
        kwg,
        unicode_sorted_tiles: &unicode_sorted_tiles,
        tile_mapping: &tile_mapping,
        nodes: &mut nodes,
        node_indexes: &mut node_indexes,
        letter_sets: &mut letter_sets,
    };

    // a run whose arcs are still to write: its first node, where its next arc
    // goes, its arcs, and the next of unicode_sorted_tiles
    struct Run {
        first_p: i32,
        w: u32,
        arc_set_bitset: u64,
        at: usize,
    }

    // where a run's nodes go, and on its first visit, the run
    fn enter<N: kwg::Node>(env: &mut Env<'_, N>, mut p: i32) -> error::Returns<(u32, Option<Run>)> {
        let mut w = env.node_indexes[p as usize];
        // The first node is at index 0, but the structure is acyclic.
        if w != 0 {
            return Ok((w, None));
        }
        w = u32::try_from(env.nodes.len())?;
        env.node_indexes[p as usize] = w;
        let mut letter_set_bitset = 0u64;
        let mut arc_set_bitset = 0u64;
        let orig_p = p;
        env.nodes.push(0);
        loop {
            let node = env.kwg.node_in_run(p);
            let tile = node.tile();
            // Remap later after dedup.
            letter_set_bitset |= u64::from(node.accepts()) << tile;
            if node.arc_index() != 0 {
                arc_set_bitset |= 1 << tile;
                env.nodes.push(0); // reserve the space first
            }
            if node.is_end() {
                break;
            }
            p += 1;
        }
        letter_set_bitset &= !1; // disregard the 00 bit
        let mut letter_set_index = u32::try_from(env.letter_sets.len())?;
        letter_set_index = *env
            .letter_sets
            .entry(letter_set_bitset)
            .or_insert(letter_set_index);
        let orig_w = w;
        w += 1;
        env.nodes[orig_w as usize] =
            ((u32::try_from(env.nodes.len())? - w) << 24) | (letter_set_index & 0xffffff);
        let run = Run {
            first_p: orig_p,
            w,
            arc_set_bitset,
            at: 0,
        };
        Ok((orig_w, Some(run)))
    }

    // the runs begun wait in a list, however long the words
    fn iter<N: kwg::Node>(env: &mut Env<'_, N>, p: i32) -> error::Returns<()> {
        let mut runs = Vec::new();
        runs.extend(enter(env, p)?.1);
        while let Some(run) = runs.last_mut() {
            // Iteration must follow remapped order.
            let Some(&(tile, _)) = env.unicode_sorted_tiles.get(run.at) else {
                runs.pop();
                continue;
            };
            run.at += 1;
            if run.arc_set_bitset & (1 << tile) != 0 {
                // Arc exists, so do unguarded linear search for that tile.
                let mut p = run.first_p;
                while env.kwg.node_in_run(p).tile() != tile {
                    p += 1;
                }
                let (to, begun) = enter(env, env.kwg.node_in_run(p).arc_index())?;
                env.nodes[run.w as usize] =
                    (u32::from(env.tile_mapping[tile as usize]) << 24) | (to & 0xffffff);
                run.w += 1;
                runs.extend(begun);
            }
        }
        Ok(())
    }

    iter(
        &mut env,
        kwg.node_in_run(match build_format {
            MacondoFormat::Dawg => 0,
            MacondoFormat::Gaddag => 1,
        })
        .arc_index(),
    )?;

    let mut bin = vec![
        0u8;
        4 + (1 + lexicon_name.len())
            + (4 + (alphabet_len_excluding_blank as usize) * 4)
            + (4 + letter_sets.len() * 8)
            + (4 + nodes.len() * 4)
    ];
    let mut w = 0;
    bin[w..w + 4].copy_from_slice(match build_format {
        MacondoFormat::Dawg => b"cdwg",
        MacondoFormat::Gaddag => b"cgdg",
    });
    w += 4;

    bin[w] = lexicon_name.len() as u8;
    w += 1;
    bin[w..w + lexicon_name.len()].copy_from_slice(lexicon_name.as_bytes());
    w += lexicon_name.len();

    bin[w..w + 4].copy_from_slice(&u32::from(alphabet_len_excluding_blank).to_be_bytes());
    w += 4;
    for tile in 1..alphabet.len() {
        let z = w + tile_mapping[tile as usize] as usize * 4;
        // This format only supports one codepoint per alphabet.
        let mut char_iter = alphabet.of_rack(tile).unwrap().chars();
        let (Some(c), None) = (char_iter.next(), char_iter.next()) else {
            return Err("tile is not one codepoint".into());
        };
        bin[z..z + 4].copy_from_slice(&(c as u32).to_be_bytes());
    }
    w += alphabet_len_excluding_blank as usize * 4;

    bin[w..w + 4].copy_from_slice(&u32::try_from(letter_sets.len())?.to_be_bytes());
    w += 4;
    for (&letter_set_bitset, &letter_set_index) in &letter_sets {
        let z = w + (letter_set_index as usize) * 8;
        let mut remapped_letter_set_bitset = 0u64;
        for tile in 1..alphabet.len() {
            remapped_letter_set_bitset |=
                u64::from(letter_set_bitset & (1 << tile) != 0) << tile_mapping[tile as usize];
        }
        bin[z..z + 8].copy_from_slice(&remapped_letter_set_bitset.to_be_bytes());
    }
    w += letter_sets.len() * 8;

    bin[w..w + 4].copy_from_slice(&u32::try_from(nodes.len())?.to_be_bytes());
    w += 4;
    for node in nodes {
        bin[w..w + 4].copy_from_slice(&node.to_be_bytes());
        w += 4;
    }

    Ok(bin.into_boxed_slice())
}

#[inline(always)]
fn str1_to_windows_u8(s: &str) -> Option<u8> {
    let mut chars = s.chars();
    if let Some(first_char) = chars.next()
        && first_char as u32 <= 0xff
        && chars.next().is_none()
    {
        return Some(first_char as u8); // pretend iso-8859-1 is very similar to unicode.
    }
    None
}

#[inline(always)]
fn str_to_windows_vec_u8(s: &str, v: &mut Vec<u8>) -> Option<()> {
    for ch in s.chars() {
        if ch as u32 <= 0xff {
            v.push(ch as u8); // pretend iso-8859-1 is very similar to unicode.
        } else {
            return None;
        }
    }
    Some(())
}

#[inline(always)]
pub fn to_lxd<'a, N: kwg::Node>(
    kwg: &'a kwg::Kwg<N>,
    alphabet: &'a alphabet::Alphabet,
    title_str_unicode: &'a str,
    date_str_unicode: &'a str,
) -> error::Returns<Box<[u8]>> {
    let mut title_str_windows = Vec::new();
    str_to_windows_vec_u8(title_str_unicode, &mut title_str_windows).ok_or("unsupported title")?;
    if title_str_windows.len() > 31 {
        return Err("title too long".into());
    }
    let mut date_str_windows = Vec::new();
    str_to_windows_vec_u8(date_str_unicode, &mut date_str_windows).ok_or("unsupported date")?;
    if date_str_windows.len() > 19 {
        return Err("date too long".into());
    }

    let mut nodes = Vec::new();
    nodes.push(0x8a800000);
    nodes.push(0x8a800002);

    let mut node_indexes = vec![0u32; kwg.0.len()];
    let mut word_counts = vec![0u32; kwg.0.len()];

    struct Env<'a, N: kwg::Node> {
        alphabet: &'a alphabet::Alphabet,
        kwg: &'a kwg::Kwg<N>,
        node_indexes: &'a mut [u32],
        word_counts: &'a mut [u32],
        nodes: &'a mut Vec<u32>,
    }
    let mut env = Env {
        alphabet,
        kwg,
        nodes: &mut nodes,
        word_counts: &mut word_counts,
        node_indexes: &mut node_indexes,
    };

    // a run being written: its first node, the node it is at, where that goes,
    // and the words so far
    struct Run {
        first_p: i32,
        p: i32,
        w: u32,
        word_counts: u32,
    }

    fn enter<N: kwg::Node>(env: &mut Env<'_, N>, mut p: i32) -> error::Returns<Run> {
        let w = u32::try_from(env.nodes.len())?;
        env.node_indexes[p as usize] = w;

        let first_p = p;
        loop {
            env.nodes.push(0); // reserve the space first
            let node = env.kwg.node_in_run(p);
            if node.is_end() {
                break;
            }
            p += 1;
        }
        Ok(Run {
            first_p,
            p: first_p,
            w,
            word_counts: 0,
        })
    }

    // the runs begun wait in a list, however long the words
    fn iter<N: kwg::Node>(env: &mut Env<'_, N>, p: i32) -> error::Returns<()> {
        // assume iteration order is same. (only true for english.)
        let mut runs = vec![enter(env, p)?];
        while let Some(run) = runs.last_mut() {
            let node = env.kwg.node_in_run(run.p);
            let next_p = node.arc_index();
            let mut next_w = 0;
            if next_p != 0 {
                next_w = env.node_indexes[next_p as usize];
                if next_w == 0 {
                    runs.push(enter(env, next_p)?);
                    continue;
                }
                run.word_counts += env.word_counts[next_p as usize];
            }
            run.word_counts += u32::from(node.accepts());
            env.nodes[run.w as usize] = (u32::from(node.is_end()) << 31)
                | (u32::from(node.accepts()) << 30)
                | (u32::from(
                    env.alphabet
                        .of_rack(node.tile())
                        .and_then(str1_to_windows_u8)
                        .ok_or("unrepresentable letter")?,
                ) << 22)
                | (next_w & 0x3fffff);
            if node.is_end() {
                env.word_counts[run.first_p as usize] = run.word_counts;
                runs.pop();
            } else {
                run.p += 1;
                run.w += 1;
            }
        }
        Ok(())
    }

    let root_p = kwg.node_in_run(0).arc_index();
    iter(&mut env, root_p)?;

    if word_counts[root_p as usize] == 0 {
        nodes.truncate(2);
        nodes.push(0x8a800000);
    }

    let mut bin = vec![0u8; 64 + (nodes.len() * 4)];
    let mut w = 0;
    bin[w..w + 4].copy_from_slice(&0x40u32.to_le_bytes());
    w += 4;
    bin[w..w + 4].copy_from_slice(&u32::try_from(nodes.len())?.to_le_bytes());
    w += 4;
    bin[w..w + title_str_windows.len()].copy_from_slice(&title_str_windows);
    w += 32;
    bin[w..w + date_str_windows.len()].copy_from_slice(&date_str_windows);
    w += 20;
    bin[w..w + 4].copy_from_slice(&word_counts[root_p as usize].to_le_bytes());
    w += 4;

    for node in nodes {
        bin[w..w + 4].copy_from_slice(&node.to_le_bytes());
        w += 4;
    }

    Ok(bin.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[inline]
    fn a_macondo_export_refuses_what_its_format_cannot_hold() {
        let kwg = kwg::kbwg_from_bytes_alloc(kwg::EMPTY_KWG_BYTES.to_vec(), false).unwrap();
        let english = alphabet::make_english_alphabet();
        assert!(to_macondo(&kwg, &english, "CSW24", MacondoFormat::Dawg).is_ok());
        assert!(to_macondo(&kwg, &english, &"X".repeat(256), MacondoFormat::Dawg).is_err());
        // its [CH] is one tile of four codepoints
        let spanish = alphabet::make_spanish_alphabet();
        assert!(to_macondo(&kwg, &spanish, "test", MacondoFormat::Gaddag).is_err());
    }
}
