// Copyright (C) 2020-2026 Andy Kurnia.

use crate::kwg::{Kwg, Node};

pub struct Step {
    first: i32,
    second: Vec<i32>,
}

impl Default for Step {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Step {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            first: 0,
            second: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn step<N: Node>(&self, graph: &Kwg<N>, tile: u8) -> Option<Self> {
        let mut next = Self {
            first: -1,
            second: Vec::new(),
        };
        let mut keep = |p: i32| {
            if p > 0 && !next.second.contains(&p) {
                next.second.push(p);
            }
        };
        for &p in &self.second {
            keep(graph.seek(p, tile));
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            keep(graph.seek(0, tile));
        }
        if self.first >= 0 {
            next.first = graph.seek(self.first, tile);
        }
        (next.first > 0 || !next.second.is_empty()).then_some(next)
    }

    #[inline(always)]
    pub fn accepts<N: Node>(&self, graph: &Kwg<N>) -> bool {
        (self.first > 0 && graph.node_in_run(self.first).accepts())
            || self.second.iter().any(|&p| graph.node_in_run(p).accepts())
    }
}

pub struct StackedStep {
    first: i32,
    lo: usize,
}
impl StackedStep {
    #[inline(always)]
    pub fn new() -> Self {
        Self { first: 0, lo: 0 }
    }
    #[inline(always)]
    pub fn step<N: Node>(
        &self,
        graph: &Kwg<N>,
        roots: &[i32],
        stack: &mut Vec<i32>,
        tile: u8,
    ) -> Option<Self> {
        let hi = stack.len();
        let lo = self.lo;
        for i in lo..hi {
            let p = graph.seek(stack[i], tile);
            keep(stack, hi, p);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            keep(stack, hi, roots[tile as usize]);
        }
        let first = if self.first >= 0 {
            graph.seek(self.first, tile)
        } else {
            -1
        };
        if first > 0 || stack.len() > hi {
            Some(Self { first, lo: hi })
        } else {
            None
        }
    }
    // step, finding each tile's arc from the run letters of an ascending graph
    #[inline(always)]
    pub fn step_in<N: Node>(
        &self,
        graph: &Kwg<N>,
        arcs: &[u64],
        roots: &[i32],
        stack: &mut Vec<i32>,
        tile: u8,
    ) -> Option<Self> {
        let hi = stack.len();
        let lo = self.lo;
        for i in lo..hi {
            let p = seek_in(graph, arcs, stack[i], tile);
            keep(stack, hi, p);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            keep(stack, hi, roots[tile as usize]);
        }
        let first = if self.first >= 0 {
            seek_in(graph, arcs, self.first, tile)
        } else {
            -1
        };
        if first > 0 || stack.len() > hi {
            Some(Self { first, lo: hi })
        } else {
            None
        }
    }
    #[inline(always)]
    pub fn accepts<N: Node>(&self, graph: &Kwg<N>, stack: &[i32]) -> bool {
        (self.first > 0 && graph.node_in_run(self.first).accepts())
            || stack[self.lo..]
                .iter()
                .any(|&p| graph.node_in_run(p).accepts())
    }
    // the tiles a step can take, a bit each, root_bits being roots' arcs
    #[inline(always)]
    pub fn reach<N: Node>(&self, graph: &Kwg<N>, root_bits: u64, stack: &[i32]) -> u64 {
        let mut bits = 0;
        if self.first >= 0 {
            bits |= arc_bits(graph, self.first);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            bits |= root_bits;
        }
        for &p in &stack[self.lo..] {
            bits |= arc_bits(graph, p);
        }
        bits
    }
    // reach from the run letters of the graph's nodes (Kwg::fill_run_bits)
    #[inline(always)]
    pub fn reach_in<N: Node>(
        &self,
        graph: &Kwg<N>,
        arcs: &[u64],
        root_bits: u64,
        stack: &[i32],
    ) -> u64 {
        let mut bits = 0;
        if self.first >= 0 {
            bits |= run_below(graph, arcs, self.first);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            bits |= root_bits;
        }
        for &p in &stack[self.lo..] {
            bits |= run_below(graph, arcs, p);
        }
        bits
    }
    // accepting from the same
    #[inline(always)]
    pub fn accepting_in<N: Node>(
        &self,
        graph: &Kwg<N>,
        accepting: &[u64],
        root_bits: u64,
        stack: &[i32],
    ) -> u64 {
        let mut bits = 0;
        if self.first >= 0 {
            bits |= run_below(graph, accepting, self.first);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            bits |= root_bits;
        }
        for &p in &stack[self.lo..] {
            bits |= run_below(graph, accepting, p);
        }
        bits
    }
    // the tiles a step can take that leave a word, a bit each
    #[inline(always)]
    pub fn accepting<N: Node>(&self, graph: &Kwg<N>, root_bits: u64, stack: &[i32]) -> u64 {
        let mut bits = 0;
        if self.first >= 0 {
            bits |= arc_accepting_bits(graph, self.first);
        }
        if self.first > 0 && graph.node_in_run(self.first).accepts() {
            bits |= root_bits;
        }
        for &p in &stack[self.lo..] {
            bits |= arc_accepting_bits(graph, p);
        }
        bits
    }
}

// seek, from the run letters of a graph whose runs ascend
#[inline(always)]
fn seek_in<N: Node>(graph: &Kwg<N>, arcs: &[u64], p: i32, tile: u8) -> i32 {
    if p >= 0 {
        let at = graph.node_in_run(p).arc_index();
        if at > 0 {
            let bits = arcs[at as usize];
            if bits >> tile & 1 != 0 {
                return at + (bits & ((1u64 << tile) - 1)).count_ones() as i32;
            }
        }
    }
    -1
}

// the tiles a run's nodes hold, from the run letters of its first node, for
// the arcs below p
#[inline(always)]
fn run_below<N: Node>(graph: &Kwg<N>, bits: &[u64], p: i32) -> u64 {
    let at = graph.node_in_run(p).arc_index();
    if at > 0 { bits[at as usize] } else { 0 }
}

// the tiles seek finds from p, a bit each
#[inline(always)]
fn arc_bits<N: Node>(graph: &Kwg<N>, p: i32) -> u64 {
    let mut bits = 0u64;
    let mut at = graph.node_in_run(p).arc_index();
    if at > 0 {
        loop {
            let node = graph.node_in_run(at);
            bits |= 1u64.wrapping_shl(node.tile().into());
            if node.is_end() {
                break;
            }
            at += 1;
        }
    }
    bits
}

// the same for the tiles whose arcs end a word
#[inline(always)]
fn arc_accepting_bits<N: Node>(graph: &Kwg<N>, p: i32) -> u64 {
    let mut bits = 0u64;
    let mut at = graph.node_in_run(p).arc_index();
    if at > 0 {
        loop {
            let node = graph.node_in_run(at);
            bits |= u64::from(node.accepts()) << (node.tile() & 63);
            if node.is_end() {
                break;
            }
            at += 1;
        }
    }
    bits
}
#[inline(always)]
fn keep(stack: &mut Vec<i32>, hi: usize, p: i32) {
    if p > 0 && !stack[hi..].contains(&p) {
        stack.push(p);
    }
}

// each tile's arc from the root, as seek gives it
#[inline(always)]
pub fn roots<N: Node>(graph: &Kwg<N>, alphabet_len: u8, roots: &mut [i32]) {
    for tile in 0..alphabet_len {
        roots[tile as usize] = graph.seek(0, tile);
    }
}

impl Default for StackedStep {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

// whether the tiles are a dictionary word from the dawg root
#[inline(always)]
fn from_root<N: Node>(graph: &Kwg<N>, tiles: &[u8]) -> bool {
    let mut p = 0;
    for &tile in tiles {
        p = graph.seek(p, tile);
        if p <= 0 {
            return false;
        }
    }
    graph.node_in_run(p).accepts()
}

// accept a dictionary word or two joined words from the dawg root
pub fn accepts<N: Node>(graph: &Kwg<N>, word: &[u8]) -> bool {
    if graph.0.is_empty() || word.contains(&0) {
        return false;
    }
    let mut p = 0;
    for (k, &tile) in word.iter().enumerate() {
        if k > 0 && graph.node_in_run(p).accepts() && from_root(graph, &word[k..]) {
            return true;
        }
        p = graph.seek(p, tile);
        if p <= 0 {
            return false;
        }
    }
    graph.node_in_run(p).accepts()
}

// each way to read a word as a word or two joined words, by the first word's
// length: the whole length when the word alone is a word, then each split into
// two words, the shorter first word first
fn partitionings_by(word: &[u8], mut is_word: impl FnMut(&[u8]) -> bool) -> Vec<usize> {
    let whole = is_word(word).then_some(word.len());
    whole
        .into_iter()
        .chain((1..word.len()).filter(|&k| is_word(&word[..k]) && is_word(&word[k..])))
        .collect()
}

// each way accepts takes a word, by the first word's length (partitionings_by)
pub fn partitionings<N: Node>(graph: &Kwg<N>, word: &[u8]) -> Vec<usize> {
    if graph.0.is_empty() || word.contains(&0) {
        return Vec::new();
    }
    partitionings_by(word, |tiles| from_root(graph, tiles))
}

// each way a word reads under jumbled woadwage rules, by the first part's
// length (partitionings_by): a part is any arrangement of a word, whose
// alphagram the kad holds
pub fn jumbled_partitionings<N: Node>(kad: &Kwg<N>, word: &[u8]) -> Vec<usize> {
    if kad.0.is_empty() || word.is_empty() || word.contains(&0) {
        return Vec::new();
    }
    let mut alphagram = Vec::with_capacity(word.len());
    partitionings_by(word, |tiles| {
        alphagram.clear();
        alphagram.extend_from_slice(tiles);
        alphagram.sort_unstable();
        from_root(kad, &alphagram)
    })
}

struct AnagramFrame {
    next: i32,
    restart: i32,
    first_len: Option<usize>, // the first word's, once the second starts
    spent: Option<u8>,
}

// each full-rack spelling of a word or two joined words, and the first word's
// length (the whole length for one word), each time the walk comes to it, with
// tile zero as a blank
fn each_spelling<N: Node>(graph: &Kwg<N>, rack: &[u8], mut found: impl FnMut(&[u8], usize)) {
    let Some(root) = graph.0.first() else {
        return;
    };
    if rack.is_empty() {
        return;
    }
    let root = root.arc_index();
    let mut counts = [0usize; u8::MAX as usize + 1];
    for &tile in rack {
        counts[tile as usize] += 1;
    }

    let mut spelling = Vec::new();
    let mut stack = vec![AnagramFrame {
        next: root,
        restart: 0,
        first_len: None,
        spent: None,
    }];
    while let Some(frame) = stack.last_mut() {
        if frame.next <= 0 && frame.restart > 0 {
            frame.next = std::mem::take(&mut frame.restart);
            frame.first_len = Some(spelling.len());
        }
        if frame.next <= 0 {
            if let Some(spent) = frame.spent {
                counts[spent as usize] += 1;
                spelling.pop();
            }
            stack.pop();
            continue;
        }
        let node = graph.node_in_run(frame.next);
        frame.next = if node.is_end() { 0 } else { frame.next + 1 };
        let tile = node.tile();
        let spent = if counts[tile as usize] > 0 { tile } else { 0 };
        if tile == 0 || counts[spent as usize] == 0 {
            continue;
        }

        spelling.push(tile);
        if spelling.len() == rack.len() {
            if node.accepts() {
                found(&spelling, frame.first_len.unwrap_or(spelling.len()));
            }
            spelling.pop();
        } else {
            counts[spent as usize] -= 1;
            let first_len = frame.first_len;
            stack.push(AnagramFrame {
                next: node.arc_index(),
                restart: if first_len.is_none() && node.accepts() {
                    root
                } else {
                    0
                },
                first_len,
                spent: Some(spent),
            });
        }
    }
}

// find distinct full-rack spellings in tile order, with tile zero as a blank
pub fn anagrams<N: Node>(graph: &Kwg<N>, rack: &[u8]) -> Vec<Vec<u8>> {
    let mut spellings = std::collections::BTreeSet::<Vec<u8>>::new();
    each_spelling(graph, rack, |spelling, _| {
        if !spellings.contains(spelling) {
            spellings.insert(spelling.to_vec());
        }
    });
    spellings.into_iter().collect()
}

// what a full rack makes under jumbled woadwage rules, each as its tiles and
// its first part's length: each word's alphagram, then each two words'
// alphagrams joined, the lesser first; tile zero is a blank
pub fn jumbled_anagrams<N: Node>(kad: &Kwg<N>, rack: &[u8]) -> Vec<(Vec<u8>, usize)> {
    let mut answers = std::collections::BTreeSet::new();
    each_spelling(kad, rack, |spelling, first_len| {
        let (first, second) = spelling.split_at(first_len);
        if second.is_empty() || first <= second {
            answers.insert((!second.is_empty(), first.to_vec(), second.to_vec()));
        }
    });
    answers
        .into_iter()
        .map(|(_, first, second)| {
            let first_len = first.len();
            ([first, second].concat(), first_len)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, build, kwg};
    use std::collections::BTreeSet;

    fn graph_for(words: &[Vec<u8>]) -> Kwg<kwg::Node24> {
        let mut words = words.to_vec();
        words.sort_unstable();
        let words = words
            .iter()
            .map(|word| bites::Bites::from(word.as_slice()))
            .collect::<Vec<_>>();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap()
    }

    fn explicit_variant(words: &[Vec<u8>]) -> BTreeSet<Vec<u8>> {
        words
            .iter()
            .cloned()
            .chain(
                words
                    .iter()
                    .flat_map(|a| words.iter().map(|b| [a.as_slice(), b.as_slice()].concat())),
            )
            .collect()
    }

    fn tile_strings(tiles: &[u8], max_len: usize) -> Vec<Vec<u8>> {
        let mut all = vec![Vec::new()];
        let mut current = 0;
        for _ in 0..max_len {
            let end = all.len();
            for i in current..end {
                for &tile in tiles {
                    let mut next = all[i].clone();
                    next.push(tile);
                    all.push(next);
                }
            }
            current = end;
        }
        all
    }

    #[test]
    fn checks_words_and_all_possible_splits() {
        let words = vec![vec![1], vec![1, 1], vec![1, 2], vec![2, 3], vec![3, 2, 1]];
        let graph = graph_for(&words);
        let explicit = explicit_variant(&words);
        for word in tile_strings(&[1, 2, 3, 4], 6) {
            assert_eq!(accepts(&graph, &word), explicit.contains(&word), "{word:?}");
        }
        assert!(!accepts(&graph, &[1, 0, 2]));
        let long = graph_for(&[vec![1; 150], vec![2; 100]]);
        assert!(accepts(&long, &[[1; 150], [2; 150]].concat()[..250]));
        assert!(!accepts(&long, &[[1; 150], [2; 150]].concat()[..251]));
    }

    #[test]
    fn lists_the_word_alone_then_each_split_into_two_words() {
        let words = vec![vec![1], vec![1, 1], vec![1, 2], vec![2, 3], vec![3, 2, 1]];
        let graph = graph_for(&words);
        let is_word = |tiles: &[u8]| words.iter().any(|word| word == tiles);
        for word in tile_strings(&[1, 2, 3, 4], 6) {
            let expected = (word.len()..=word.len())
                .chain(1..word.len())
                .filter(|&k| {
                    k > 0 && is_word(&word[..k]) && (k == word.len() || is_word(&word[k..]))
                })
                .collect::<Vec<_>>();
            let got = partitionings(&graph, &word);
            assert_eq!(got, expected, "{word:?}");
            assert_eq!(!got.is_empty(), accepts(&graph, &word), "{word:?}");
        }
        assert_eq!(partitionings(&graph, &[1, 1, 1]), [1, 2]);
        assert_eq!(partitionings(&graph, &[1, 1]), [2, 1]);
        assert!(partitionings(&graph, &[1, 0, 2]).is_empty());
        let long = graph_for(&[vec![1; 150], vec![2; 100]]);
        let tiles = [[1; 150], [2; 150]].concat();
        assert_eq!(partitionings(&long, &tiles[..250]), [150]);
        assert!(partitionings(&long, &tiles[..251]).is_empty());
    }

    #[test]
    fn lists_each_way_a_word_reads_as_jumbles_of_words() {
        let words = vec![
            vec![4, 1],
            vec![2, 3],
            vec![4, 1, 2, 3],
            vec![4],
            vec![1, 1],
        ];
        let kad = crate::jumbled_woadwage::tests::kad_for(&words);
        let alphagram = |tiles: &[u8]| {
            let mut tiles = tiles.to_vec();
            tiles.sort_unstable();
            tiles
        };
        let alphagrams = words
            .iter()
            .map(|word| alphagram(word))
            .collect::<BTreeSet<_>>();
        let is_jumble = |tiles: &[u8]| alphagrams.contains(&alphagram(tiles));
        for word in tile_strings(&[1, 2, 3, 4, 5], 6) {
            let expected = (word.len()..=word.len())
                .chain(1..word.len())
                .filter(|&k| {
                    k > 0 && is_jumble(&word[..k]) && (k == word.len() || is_jumble(&word[k..]))
                })
                .collect::<Vec<_>>();
            let got = jumbled_partitionings(&kad, &word);
            assert_eq!(got, expected, "{word:?}");
            assert_eq!(
                !got.is_empty(),
                crate::jumbled_woadwage::accepts(&kad, &word),
                "{word:?}"
            );
        }
        assert_eq!(jumbled_partitionings(&kad, &[3, 2, 1, 4]), [4, 2]);
        assert_eq!(jumbled_partitionings(&kad, &[3, 2, 4, 1, 4]), [4]);
        assert!(jumbled_partitionings(&kad, &[4, 0, 1]).is_empty());
        let long =
            crate::jumbled_woadwage::tests::kad_for(&[vec![1; 150], vec![2; 100], vec![1; 44]]);
        assert_eq!(
            jumbled_partitionings(&long, &[vec![2; 100], vec![1; 150]].concat()),
            [100]
        );
        // 300 of a tile reads only as two jumbles of the 150
        assert_eq!(jumbled_partitionings(&long, &[1; 300]), [150]);
    }

    #[test]
    fn a_step_at_a_time_is_a_word_or_two_joined_words() {
        let words = vec![vec![1], vec![1, 1], vec![1, 2], vec![2, 3], vec![3, 2, 1]];
        let graph = graph_for(&words);
        let explicit = explicit_variant(&words);
        for word in tile_strings(&[1, 2, 3, 4], 6) {
            let mut state = Some(Step::new());
            for &tile in &word {
                state = state.and_then(|state| state.step(&graph, tile));
            }
            let stepped = !word.is_empty() && state.is_some_and(|state| state.accepts(&graph));
            assert_eq!(stepped, explicit.contains(&word), "{word:?}");
        }
        assert!(accepts(&graph, &[1, 2, 1, 2]));
        assert!(accepts(&graph, &[1, 1, 1]));
        assert!(!accepts(&graph, &[3, 2, 1, 1, 2, 3]));
    }

    #[test]
    fn finds_distinct_full_rack_spellings_with_or_without_blanks() {
        let words = vec![vec![1], vec![1, 1], vec![1, 2], vec![2, 3], vec![3, 2, 1]];
        let graph = graph_for(&words);
        let explicit = explicit_variant(&words);
        for mut rack in tile_strings(&[0, 1, 2, 3, 4], 4) {
            rack.sort_unstable();
            let expected = explicit
                .iter()
                .filter(|word| {
                    if word.len() != rack.len() {
                        return false;
                    }
                    let mut letters = word.to_vec();
                    for &tile in rack.iter().filter(|&&tile| tile != 0) {
                        let Some(index) = letters.iter().position(|&letter| letter == tile) else {
                            return false;
                        };
                        letters.swap_remove(index);
                    }
                    true
                })
                .cloned()
                .collect::<Vec<_>>();
            assert_eq!(anagrams(&graph, &rack), expected, "{rack:?}");
        }
    }

    #[test]
    fn finds_the_alphagrams_or_pairs_of_them_a_jumbled_full_rack_makes() {
        let words = vec![
            vec![4, 1],
            vec![2, 3],
            vec![4, 1, 2, 3],
            vec![4],
            vec![1, 1],
        ];
        let kad = crate::jumbled_woadwage::tests::kad_for(&words);
        let alphagrams = words
            .iter()
            .map(|word| {
                let mut word = word.clone();
                word.sort_unstable();
                word
            })
            .collect::<BTreeSet<_>>();
        for mut rack in tile_strings(&[0, 1, 2, 3, 4, 5], 5) {
            rack.sort_unstable();
            let fits = |tiles: &[u8]| {
                if tiles.len() != rack.len() {
                    return false;
                }
                let mut letters = tiles.to_vec();
                for &tile in rack.iter().filter(|&&tile| tile != 0) {
                    let Some(index) = letters.iter().position(|&letter| letter == tile) else {
                        return false;
                    };
                    letters.swap_remove(index);
                }
                true
            };
            let wholes = (alphagrams.iter())
                .filter(|word| fits(word))
                .map(|word| (word.clone(), word.len()));
            let pairs = (alphagrams.iter())
                .flat_map(|a| alphagrams.range(a.clone()..).map(move |b| [&a[..], &b[..]]))
                .filter(|pair| fits(&pair.concat()))
                .map(|pair| (pair.concat(), pair[0].len()));
            assert_eq!(
                jumbled_anagrams(&kad, &rack),
                wholes.chain(pairs).collect::<Vec<_>>(),
                "{rack:?}"
            );
        }
        assert_eq!(
            jumbled_anagrams(&kad, &[1, 2, 3, 4]),
            [(vec![1, 2, 3, 4], 4), (vec![1, 4, 2, 3], 2)]
        );
    }
}
