// Copyright (C) 2020-2027 Andy Kurnia.

use super::{alphabet, kwg};

#[derive(Clone)]
pub struct Pascal {
    raw: Vec<u64>,
    rows: usize,
}

impl Pascal {
    #[inline(always)]
    fn new() -> Self {
        Self {
            raw: vec![1],
            rows: 1,
        }
    }

    #[inline(always)]
    fn row(&mut self, row: usize) -> &[u64] {
        while self.rows <= row {
            let start = self.rows * (self.rows - 1) / 2;
            let mut v = 0;
            for i in start..(start + self.rows) {
                let x = self.raw[i];
                // here wrong answer is better than no answer
                self.raw.push(x.saturating_add(v));
                v = x;
            }
            self.raw.push(1);
            self.rows += 1;
        }
        let start = row * (row + 1) / 2;
        &self.raw[start..start + row + 1]
    }

    #[inline(always)]
    pub fn with_rows(num_rows: usize) -> Self {
        let mut p = Self::new();
        if num_rows > 1 {
            p.row(num_rows - 1);
        }
        p
    }

    // C(n, k), 0 when k > n; row n must already be built (with_rows), else it
    // panics
    #[inline(always)]
    pub fn binom(&self, n: usize, k: usize) -> u64 {
        if k > n {
            0
        } else {
            self.raw[n * (n + 1) / 2 + k]
        }
    }
}

#[derive(Clone)]
pub struct WordProbability {
    dp: Box<[u64]>,
    pascal: Pascal,
    alphabet_freqs: Box<[u8]>,
    word_tally: Box<[usize]>,
}

impl WordProbability {
    #[inline(always)]
    pub fn new(alphabet: &alphabet::Alphabet) -> Self {
        let alphabet_freqs = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Box<_>>();
        let word_tally = vec![0; alphabet_freqs.len()].into_boxed_slice();

        let max_freq = alphabet_freqs.iter().copied().max().unwrap_or(0) as usize;
        Self {
            dp: vec![0; alphabet_freqs[0] as usize + 1].into_boxed_slice(),
            pascal: Pascal::with_rows(max_freq + 1),
            alphabet_freqs,
            word_tally,
        }
    }

    #[inline(always)]
    pub fn word_draw_ways(&mut self, word: &[u8]) -> u64 {
        self.dp.iter_mut().for_each(|m| *m = 0);
        self.dp[0] = 1;
        self.word_tally.iter_mut().for_each(|m| *m = 0);
        word.iter().for_each(|&c| self.word_tally[c as usize] += 1);
        let n_blanks = self.alphabet_freqs[0] as isize;
        for c in 1..self.alphabet_freqs.len() {
            let n_c_in_word = self.word_tally[c] as isize;
            if n_c_in_word != 0 {
                let n_c_in_bag = self.alphabet_freqs[c] as isize;
                let this_pas = self.pascal.row(n_c_in_bag as usize);
                for j in (0..=n_blanks).rev() {
                    let baseline = j - n_c_in_word;
                    let mut v = 0;
                    for k in 0.max(baseline)..=(baseline + n_c_in_bag).min(j) {
                        // here too, wrong answer is better than no answer
                        v = (self.dp[k as usize].saturating_mul(this_pas[(k - baseline) as usize]))
                            .saturating_add(v);
                    }
                    self.dp[j as usize] = v;
                }
            }
        }
        self.dp
            .iter()
            .zip(self.pascal.row(n_blanks as usize))
            .map(|(&prob, &pas)| prob.saturating_mul(pas))
            .fold(0, u64::saturating_add)
    }

    // the nodes the word is of wait in a list, however long the word
    fn get_max_probs_by_len_iter<N: kwg::Node>(
        &mut self,
        kwg: &kwg::Kwg<N>,
        word: &mut Vec<u8>,
        v: &mut Vec<u64>,
        mut p: i32,
    ) {
        let mut before = Vec::new();
        loop {
            let mut node = kwg.node_in_run(p);
            word.push(node.tile());
            if node.accepts() {
                let l = word.len();
                while v.len() <= l {
                    v.push(0);
                }
                v[l] = v[l].max(self.word_draw_ways(word));
            }
            if node.arc_index() != 0 {
                before.push(p);
                p = node.arc_index();
                continue;
            }
            word.pop();
            while node.is_end() {
                let Some(last) = before.pop() else {
                    return;
                };
                p = last;
                node = kwg.node_in_run(p);
                word.pop();
            }
            p += 1;
        }
    }

    #[inline(always)]
    pub fn get_max_probs_by_len<N: kwg::Node>(&mut self, kwg: &kwg::Kwg<N>, v: &mut Vec<u64>) {
        v.clear();
        self.get_max_probs_by_len_iter(kwg, &mut Vec::new(), v, kwg.node_in_run(0).arc_index());
    }

    #[inline(always)]
    pub fn combination(&mut self, n: usize, r: usize) -> u64 {
        *self.pascal.row(n).get(r).unwrap_or(&0)
    }

    #[inline(always)]
    pub fn bag(&self) -> &[u8] {
        &self.alphabet_freqs
    }

    // returns 0 rather than panicking when the draw is impossible.
    #[inline(always)]
    pub fn completion_draw_ways(
        &self,
        full_rack_tally: &[u8],
        subrack_tally: &[u8],
        source: &[u8],
    ) -> u64 {
        let mut v: u64 = 1;
        for c in 0..self.alphabet_freqs.len() {
            let target = full_rack_tally[c] as isize - subrack_tally[c] as isize;
            let avail = source[c] as isize - subrack_tally[c] as isize;
            if target < 0 || avail < 0 || target > avail {
                return 0;
            }
            if target != 0 {
                v = v.saturating_mul(self.pascal.binom(avail as usize, target as usize));
            }
        }
        v
    }
}
