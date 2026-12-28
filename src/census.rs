// Copyright (C) 2020-2026 Andy Kurnia.

use super::{equity, error, infer};

pub const UNPLAYABLE: equity::Equity = equity::Equity::new(i32::MIN / 2);

pub const MAX_LETTERS: usize = 64;

// sum_over_holders pauses between the counts of so many of the first letters,
// after summing so many sets
const PAUSE_AT_LETTER: usize = 8;
const PAUSE_AFTER_SETS: u64 = if cfg!(test) { 1 << 10 } else { 1 << 18 };

pub struct MultisetLattice {
    num_letters: usize,
    rack_size: u8,
    pascal: crate::prob::Pascal,
    size_offset: Box<[u64]>,
    steps: RankSteps,
}

#[inline]
pub fn check_letters(num_letters: usize) -> crate::error::Returns<()> {
    if !(1..=MAX_LETTERS).contains(&num_letters) {
        return Err(format!(
            "a census counts 1 to {MAX_LETTERS} {}, not {num_letters}",
            crate::text::plural(&MAX_LETTERS, "letter", "letters")
        )
        .into());
    }
    Ok(())
}

impl MultisetLattice {
    // num_letters must have passed check_letters where its tool sets up (an
    // inference's, by GameConfig::supports(Op::Inference)), as this is made
    // for each inference
    #[inline(always)]
    pub fn new(num_letters: usize, rack_size: usize) -> crate::error::Returns<Self> {
        check_letters(num_letters)?;
        let rack_size_u8 = u8::try_from(rack_size)?;
        let n_max = rack_size + num_letters;

        let pascal = crate::prob::Pascal::with_rows(n_max + 1);

        let mut size_offset = vec![0u64; rack_size + 2].into_boxed_slice();
        let mut count = 1u64;
        for (s, slot) in size_offset.iter_mut().enumerate().skip(1) {
            *slot = count;
            if s <= rack_size {
                count = u64::try_from(u128::from(count) * (s + num_letters) as u128 / s as u128)
                    .ok()
                    .filter(|&n| usize::try_from(n).is_ok() && u32::try_from(n).is_ok())
                    .ok_or_else(|| {
                        format!(
                            "a census of {num_letters} {} and racks of {rack_size} has more multisets than can be counted",
                            crate::text::plural(&num_letters, "letter", "letters")
                        )
                    })?;
            }
        }
        let steps = RankSteps::new(&pascal, num_letters, rack_size);
        Ok(Self {
            num_letters,
            rack_size: rack_size_u8,
            pascal,
            size_offset,
            steps,
        })
    }

    #[inline(always)]
    fn c(&self, n: usize, k: usize) -> u64 {
        self.pascal.binom(n, k)
    }

    #[inline(always)]
    fn steps(&self) -> &RankSteps {
        &self.steps
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.size_offset[self.rack_size() + 1] as usize
    }
    #[inline]
    pub fn dense<T: Clone>(&self, value: T) -> crate::error::Returns<Vec<T>> {
        let mut table = Vec::new();
        table.try_reserve_exact(self.len())?;
        table.resize(self.len(), value);
        Ok(table)
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline(always)]
    pub fn num_letters(&self) -> usize {
        self.num_letters
    }
    #[inline(always)]
    pub fn rack_size(&self) -> usize {
        usize::from(self.rack_size)
    }

    #[inline(always)]
    pub fn full_rack_start(&self) -> usize {
        self.size_offset[self.rack_size()] as usize
    }

    // the multisets of s tiles are the indices from size_start(s) up to
    // size_start(s + 1), for s up to rack_size
    #[inline(always)]
    pub fn size_start(&self, s: usize) -> usize {
        self.size_offset[s] as usize
    }

    #[inline(always)]
    pub fn rank(&self, tally: &[u8]) -> error::Returns<u32> {
        if tally.len() > self.num_letters {
            crate::return_error!("rank tally exceeds the lattice alphabet".to_string());
        }
        Ok(u32::try_from(self.rank_wide(tally))?)
    }

    #[inline(always)]
    pub(crate) fn rank_in_lattice(&self, tally: &[u8]) -> u32 {
        self.rank_wide(tally) as u32
    }

    #[inline(always)]
    fn rank_wide(&self, tally: &[u8]) -> u64 {
        let l = self.num_letters;
        let s: usize = tally.iter().map(|&c| c as usize).sum();
        if s > self.rack_size() {
            return u64::from(u32::MAX);
        }
        let mut within: u64 = 0;
        let mut rem = s;
        for (t, &ct_raw) in tally.iter().enumerate().take(l - 1) {
            let ct = ct_raw as usize;
            let parts = l - 1 - t; // letters after position t
            for j in 0..ct {
                within += self.c((rem - j) + parts - 1, parts - 1);
            }
            rem -= ct;
        }
        self.size_offset[s] + within
    }

    // rank_in_lattice of the s tiles tally holds, whose letters are the set
    // bits of present, the tally's other counts being 0; the tally is left 0
    #[inline(always)]
    pub(crate) fn rank_present_in_lattice(
        &self,
        mut present: u64,
        tally: &mut [u8],
        s: usize,
    ) -> u32 {
        if s > self.rack_size() {
            while present != 0 {
                tally[present.trailing_zeros() as usize] = 0;
                present &= present - 1;
            }
            return u32::MAX;
        }
        let mut within = 0;
        let mut rem = s;
        while present != 0 {
            let t = present.trailing_zeros() as usize;
            present &= present - 1;
            let ct = usize::from(tally[t]);
            tally[t] = 0;
            within += self.steps.of(t, rem, ct);
            rem -= ct;
        }
        (self.size_offset[s] as usize + within) as u32
    }

    #[inline(always)]
    pub(crate) fn rank_sparse_in_lattice(
        &self,
        s: usize,
        items: impl Iterator<Item = (u8, u8)>,
    ) -> u32 {
        self.rank_sparse_wide(s, items) as u32
    }

    #[inline]
    fn rank_sparse_wide(&self, s: usize, items: impl Iterator<Item = (u8, u8)>) -> u64 {
        if s > self.rack_size() {
            return u64::from(u32::MAX);
        }
        let l = self.num_letters;
        let mut within: u64 = 0;
        let mut rem = s;
        for (letter, ct_raw) in items {
            let t = letter as usize;

            if t >= l - 1 {
                break;
            }
            let ct = ct_raw as usize;
            let parts = l - 1 - t;
            for j in 0..ct {
                within += self.c((rem - j) + parts - 1, parts - 1);
            }
            rem -= ct;
        }
        self.size_offset[s] + within
    }

    #[inline]
    pub fn rank_bytes(&self, sorted_tiles: &[u8]) -> error::Returns<u32> {
        if sorted_tiles.len() > self.rack_size() {
            return Ok(!0);
        }
        let mut tally = [0u8; MAX_LETTERS];
        for &t in sorted_tiles {
            let i = t as usize;
            if i >= self.num_letters {
                return Ok(!0);
            }
            tally[i] += 1;
        }
        self.rank(&tally[..self.num_letters])
    }

    #[inline(always)]
    pub fn unrank_into(&self, idx: usize, out: &mut [u8]) -> error::Returns<()> {
        if idx >= self.len() || out.len() < self.num_letters {
            crate::return_error!(
                "unrank index or output length is outside the lattice".to_string()
            );
        }
        self.unrank_in_lattice(idx, out);
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn unrank_in_lattice(&self, idx: usize, out: &mut [u8]) {
        let l = self.num_letters;
        let mut s = 0u8;
        while s < self.rack_size && (self.size_offset[usize::from(s) + 1] as usize) <= idx {
            s += 1;
        }
        let mut r = idx - self.size_offset[usize::from(s)] as usize;
        let mut rem = s;
        for (t, slot) in out.iter_mut().enumerate().take(l - 1) {
            let parts = l - 1 - t;
            let mut ct = 0u8;
            loop {
                let ways = self.c(usize::from(rem - ct) + parts - 1, parts - 1) as usize;
                if r < ways {
                    break;
                }
                r -= ways;
                ct += 1;
            }
            *slot = ct;
            rem -= ct;
        }
        out[l - 1] = rem;
    }

    // to each set's sum (by rank, from the sets of least tiles to the full
    // racks) those of all the sets that hold it, a letter and a size at a time
    // from the one at on (and that many into it), which moves on: false, once
    // told to pause
    #[inline]
    pub(crate) fn sum_over_holders(
        &self,
        least: usize,
        sums: &mut [f64],
        ((at, into), pause): (&mut (usize, usize), Option<infer::Pause<'_>>),
    ) -> bool {
        let start = self.size_start(least);
        let sizes = self.rack_size() - least;
        while *at < self.num_letters * sizes {
            let (letter, size) = (*at / sizes, self.rack_size() - 1 - *at % sizes);
            let from = (
                self.size_start(size) - start,
                self.size_start(size + 1) - start,
            );
            match pause {
                // a letter begun by one that paused goes on as that one cut it
                None if *into == 0 => self.add_with_one_more(letter, (0, size), from, sums),
                pause => {
                    let to = letter.min(PAUSE_AT_LETTER);
                    let letters = self.num_letters - to;
                    let (mut nth, mut added) = (0, 0);
                    let done = self.each_first((0, to), size, from, &mut |left, from| {
                        nth += 1;
                        if nth <= *into {
                            return true;
                        }
                        self.add_with_one_more(letter, (to, left), from, sums);
                        *into += 1;
                        added += self.c(left + letters - 1, letters - 1);
                        if added < PAUSE_AFTER_SETS {
                            return true;
                        }
                        added = 0;
                        pause.is_none_or(|pause| !pause())
                    });
                    if !done {
                        return false;
                    }
                }
            }
            *into = 0;
            *at += 1;
        }
        true
    }

    // each count of the letters from..to, left tiles to place from the first
    // on, to f with the tiles then left and where at and more then are, till f
    // says false
    fn each_first(
        &self,
        (from, to): (usize, usize),
        left: usize,
        (at, more): (usize, usize),
        f: &mut impl FnMut(usize, (usize, usize)) -> bool,
    ) -> bool {
        if from == to {
            return f(left, (at, more));
        }
        (0..=left).all(|of_it| {
            let at = (
                at + self.steps.of(from, left, of_it),
                more + self.steps.of(from, left + 1, of_it),
            );
            self.each_first((from + 1, to), left - of_it, at, f)
        })
    }

    // from the letter from on, with left tiles still to place: each set's sum,
    // from at on, takes that of the set with one more of letter, from more on
    fn add_with_one_more(
        &self,
        letter: usize,
        (from, left): (usize, usize),
        (at, more): (usize, usize),
        sums: &mut [f64],
    ) {
        let steps = self.steps();
        if from < letter {
            for of_it in 0..=left {
                let at = (
                    at + steps.of(from, left, of_it),
                    more + steps.of(from, left + 1, of_it),
                );
                self.add_with_one_more(letter, (from + 1, left - of_it), at, sums);
            }
            return;
        }
        let after = self.num_letters - 1 - letter;
        if after == 0 {
            sums[at] += sums[more];
            return;
        }
        for of_it in 0..=left {
            let at = at + steps.of(letter, left, of_it);
            let more = more + steps.of(letter, left + 1, of_it + 1);
            let sets = self.c(left - of_it + after - 1, after - 1) as usize;
            let (sums, holders) = sums.split_at_mut(more);
            for (sum, holder) in sums[at..][..sets].iter_mut().zip(&holders[..sets]) {
                *sum += *holder;
            }
        }
    }

    // the rank of every set of left tiles of the items (letter, count), after
    // each the tiles from it on, to f: for each letter in turn, from the
    // fewest of it on
    #[inline]
    pub(crate) fn each_set_of(
        &self,
        (items, after): (&[(u8, u8)], &[usize]),
        left: usize,
        f: &mut impl FnMut(u32),
    ) {
        let start = self.size_offset[left] as usize;
        self.each_set_from((items, after), left, start, f);
    }

    fn each_set_from(
        &self,
        (items, after): (&[(u8, u8)], &[usize]),
        left: usize,
        rank: usize,
        f: &mut impl FnMut(u32),
    ) {
        let Some((&(letter, count), rest)) = items.split_first() else {
            f(rank as u32);
            return;
        };
        for of_it in left.saturating_sub(after[1])..=left.min(count.into()) {
            let rank = rank + self.steps.of(letter.into(), left, of_it);
            self.each_set_from((rest, &after[1..]), left - of_it, rank, f);
        }
    }

    #[inline]
    pub fn tally(&self, idx: usize) -> error::Returns<Vec<u8>> {
        let mut out = vec![0u8; self.num_letters];
        self.unrank_into(idx, &mut out)?;
        Ok(out)
    }
}

#[inline]
pub fn naive_best_equity(
    lat: &MultisetLattice,
    sheet: &[i32],
    leave: &[i32],
    rack_tally: &[u8],
) -> (equity::Equity, Vec<u8>) {
    let n = lat.num_letters();
    let mut played = vec![0u8; n];
    let mut best = UNPLAYABLE.raw();
    let mut best_kept = vec![0u8; n];

    struct Ctx<'a> {
        n: usize,
        lat: &'a MultisetLattice,
        sheet: &'a [i32],
        leave: &'a [i32],
        rack: &'a [u8],
        played: &'a mut [u8],
        best: &'a mut i32,
        best_kept: &'a mut [u8],
    }
    impl Ctx<'_> {
        fn rec(&mut self, pos: usize) {
            if pos == self.n {
                let pr = self.lat.rank_in_lattice(self.played);
                if pr == !0 {
                    return;
                }

                let sv = self.sheet[pr as usize];
                let mut kept = vec![0u8; self.n];
                for (k, (&rc, &pc)) in kept
                    .iter_mut()
                    .zip(self.rack.iter().zip(self.played.iter()))
                {
                    *k = rc - pc;
                }
                let kr = self.lat.rank_in_lattice(&kept);
                if kr == !0 {
                    return;
                }
                let v = sv + self.leave[kr as usize];
                if v > *self.best {
                    *self.best = v;
                    self.best_kept.copy_from_slice(&kept);
                }
                return;
            }
            for c in 0..=self.rack[pos] {
                self.played[pos] = c;
                self.rec(pos + 1);
            }
            self.played[pos] = 0;
        }
    }
    Ctx {
        n,
        lat,
        sheet,
        leave,
        rack: rack_tally,
        played: &mut played,
        best: &mut best,
        best_kept: &mut best_kept,
    }
    .rec(0);
    let mut kept_tiles = Vec::new();
    for (t, &c) in best_kept.iter().enumerate() {
        for _ in 0..c {
            kept_tiles.push(t as u8);
        }
    }
    (equity::Equity::new(best), kept_tiles)
}

struct SplitCtx<'a> {
    nz: &'a [(usize, u8)],
    n: usize,
    lat: &'a MultisetLattice,
    sheet: &'a [i32],
    leave: &'a [i32],
    best: &'a mut i32,
}

impl SplitCtx<'_> {
    fn rec(&mut self, i: usize, s_p: usize, within_p: u64, s_k: usize, within_k: u64) {
        if i == 0 {
            // disposing the played tiles P is worth max(best word score, 0):
            // you can always EXCHANGE them for 0 (pre-endgame, bag non-empty).
            // That floor is baked into the sheet at build time (init 0; a word
            // only RAISES an entry), so an unreached or negative-scoring P
            // reads as 0 + leave(K) = the exchange-keep-K value.
            let pr = (self.lat.size_offset[s_p] + within_p) as usize;
            let kr = (self.lat.size_offset[s_k] + within_k) as usize;
            // safety: pr and kr rank P and K, the parts of a rack of at most
            // rack_size tiles the lattice holds (unrank_into's, or a tally
            // best_equity_of checked), so each is below lat.len(), the length
            // of sheet and of leave (both callers check it).
            let v =
                unsafe { *self.sheet.get_unchecked(pr) } + unsafe { *self.leave.get_unchecked(kr) };
            if v > *self.best {
                *self.best = v;
            }
            return;
        }

        let (t, cnt) = self.nz[i - 1];
        let parts = self.n - 1 - t;
        for cp in 0..=cnt {
            let ck = cnt - cp;

            let (mut dwp, mut dwk) = (0u64, 0u64);
            if t + 1 < self.n {
                let mut a = s_p + cp as usize;
                for _ in 0..cp {
                    dwp += self.lat.c(a + parts - 1, parts - 1);
                    a -= 1;
                }
                let mut b = s_k + ck as usize;
                for _ in 0..ck {
                    dwk += self.lat.c(b + parts - 1, parts - 1);
                    b -= 1;
                }
            }
            self.rec(
                i - 1,
                s_p + cp as usize,
                within_p + dwp,
                s_k + ck as usize,
                within_k + dwk,
            );
        }
    }
}

// the best split of the rack whose nonzero letters are nz, (letter, count)
// with the letters ascending and the counts summing to at most rack_size
#[inline(always)]
fn best_split_of(lat: &MultisetLattice, sheet: &[i32], leave: &[i32], nz: &[(usize, u8)]) -> i32 {
    let mut best = UNPLAYABLE.raw();
    SplitCtx {
        nz,
        n: lat.num_letters(),
        lat,
        sheet,
        leave,
        best: &mut best,
    }
    .rec(nz.len(), 0, 0, 0, 0);
    best
}

// the best leave among the sub-multisets of keep tiles of the rack given as
// its tally: its value and its rank, the smallest rank among equal values (the
// first in the order each_tally_of_size walks them); the unplayable value and
// no rank for a rack holding fewer than keep tiles, a tally the lattice does
// not hold, or a leave table not the lattice's size
#[inline]
pub fn best_keep_of(
    lat: &MultisetLattice,
    leave: &[i32],
    tally: &[u8],
    keep: usize,
) -> error::Returns<(equity::Equity, u32)> {
    let (value, rank) = best_keep_wide(lat, leave, tally, keep);
    Ok((value, u32::try_from(rank)?))
}

#[inline]
pub(crate) fn best_keep_in_lattice(
    lat: &MultisetLattice,
    leave: &[i32],
    tally: &[u8],
    keep: usize,
) -> (equity::Equity, u32) {
    let (value, rank) = best_keep_wide(lat, leave, tally, keep);
    (value, rank as u32)
}

#[inline]
fn best_keep_wide(
    lat: &MultisetLattice,
    leave: &[i32],
    tally: &[u8],
    keep: usize,
) -> (equity::Equity, u64) {
    if leave.len() != lat.len()
        || tally.len() != lat.num_letters()
        || tally.iter().map(|&c| c as usize).sum::<usize>() > lat.rack_size()
    {
        return (UNPLAYABLE, u64::from(u32::MAX));
    }
    let mut nz: [(usize, u8); MAX_LETTERS] = [(0, 0); MAX_LETTERS];
    // how many tiles the nonzero letters before each hold
    let mut below = [0usize; MAX_LETTERS + 1];
    let mut m = 0;
    for (t, &c) in tally.iter().enumerate() {
        if c > 0 {
            nz[m] = (t, c);
            below[m + 1] = below[m] + c as usize;
            m += 1;
        }
    }
    let mut best = (UNPLAYABLE.raw(), u64::from(u32::MAX));
    if keep <= below[m] {
        KeepCtx {
            nz: &nz[..m],
            below: &below[..=m],
            n: lat.num_letters(),
            lat,
            leave,
            found: &mut |value, rank| {
                if value > best.0 || (value == best.0 && rank < best.1) {
                    best = (value, rank);
                }
            },
        }
        .rec(m, 0, 0, keep);
    }
    (equity::Equity::new(best.0), best.1)
}

// the rank of a leave where several are worth the most
pub(crate) const TIED: u32 = u32::MAX;

// best_keep_in_lattice's, but TIED where several leaves are worth the most
#[inline]
pub(crate) fn lone_best_keep_in_lattice(
    lat: &MultisetLattice,
    leave: &[i32],
    tally: &[u8],
    keep: usize,
) -> (i32, u32) {
    let mut nz = [(0, 0); MAX_LETTERS];
    let mut below = [0usize; MAX_LETTERS + 1];
    let mut m = 0;
    for (t, &c) in tally.iter().enumerate() {
        if c > 0 {
            nz[m] = (t, c);
            below[m + 1] = below[m] + usize::from(c);
            m += 1;
        }
    }
    let mut best = (UNPLAYABLE.raw(), TIED);
    if keep <= below[m] {
        KeepCtx {
            nz: &nz[..m],
            below: &below[..=m],
            n: lat.num_letters(),
            lat,
            leave,
            found: &mut |value, rank| {
                if value >= best.0 {
                    let alone = value > best.0;
                    best = (value, if alone { rank as u32 } else { TIED });
                }
            },
        }
        .rec(m, 0, 0, keep);
    }
    best
}

// best_keep_in_lattice's value, the ranks of every leave worth it into ranks
#[inline]
pub(crate) fn best_keeps_in_lattice(
    lat: &MultisetLattice,
    leave: &[i32],
    tally: &[u8],
    keep: usize,
    ranks: &mut Vec<u32>,
) -> equity::Equity {
    ranks.clear();
    let mut nz = [(0, 0); MAX_LETTERS];
    let mut below = [0usize; MAX_LETTERS + 1];
    let mut m = 0;
    for (t, &c) in tally.iter().enumerate().filter(|&(_, &c)| c > 0) {
        nz[m] = (t, c);
        below[m + 1] = below[m] + usize::from(c);
        m += 1;
    }
    let mut best = UNPLAYABLE.raw();
    if keep <= below[m] {
        KeepCtx {
            nz: &nz[..m],
            below: &below[..=m],
            n: lat.num_letters(),
            lat,
            leave,
            found: &mut |value, rank| {
                if value > best {
                    best = value;
                    ranks.clear();
                }
                if value == best {
                    ranks.push(rank as u32);
                }
            },
        }
        .rec(m, 0, 0, keep);
    }
    equity::Equity::new(best)
}

// as SplitCtx, with kept tiles only: the letters are added high-to-low, and of
// each from the fewest kept that the letters below can still make up for to
// the most it holds, so every walk ends with exactly the tiles asked for kept
struct KeepCtx<'a, F> {
    nz: &'a [(usize, u8)],
    below: &'a [usize],
    n: usize,
    lat: &'a MultisetLattice,
    leave: &'a [i32],
    found: &'a mut F,
}

impl<F: FnMut(i32, u64)> KeepCtx<'_, F> {
    fn rec(&mut self, i: usize, s_k: usize, within_k: u64, left: usize) {
        if i == 0 {
            let kr = self.lat.size_offset[s_k] + within_k;
            (self.found)(self.leave[kr as usize], kr);
            return;
        }
        let (t, cnt) = self.nz[i - 1];
        let parts = self.n - 1 - t;
        for ck in left.saturating_sub(self.below[i - 1])..=(cnt as usize).min(left) {
            let mut dwk = 0u64;
            if t + 1 < self.n {
                let mut b = s_k + ck;
                for _ in 0..ck {
                    dwk += self.lat.c(b + parts - 1, parts - 1);
                    b -= 1;
                }
            }
            self.rec(i - 1, s_k + ck, within_k + dwk, left - ck);
        }
    }
}

#[inline]
pub fn best_equity_table(lat: &MultisetLattice, sheet: &[i32], leave: &[i32], out: &mut [i32]) {
    // the walk's reads are unchecked: every table is the lattice's size
    assert!(sheet.len() == lat.len() && leave.len() == lat.len() && out.len() == lat.len());
    let n = lat.num_letters();
    let mut r = [0u8; MAX_LETTERS];
    let lo = lat.full_rack_start();
    let mut nz: [(usize, u8); MAX_LETTERS] = [(0, 0); MAX_LETTERS];
    for (off, slot) in out[lo..].iter_mut().enumerate() {
        let ridx = lo + off;
        lat.unrank_in_lattice(ridx, &mut r[..n]);
        let mut m = 0;
        for (t, &c) in r[..n].iter().enumerate() {
            if c > 0 {
                nz[m] = (t, c);
                m += 1;
            }
        }
        *slot = best_split_of(lat, sheet, leave, &nz[..m]);
    }
}

// best_equity_table's answer for one rack of any size up to rack_size, given
// as its tally; UNPLAYABLE for a tally the lattice does not hold, or for a
// sheet or a leave table not the lattice's size (its reads are unchecked)
#[inline]
pub fn best_equity_of(
    lat: &MultisetLattice,
    sheet: &[i32],
    leave: &[i32],
    tally: &[u8],
) -> equity::Equity {
    if sheet.len() != lat.len()
        || leave.len() != lat.len()
        || tally.len() != lat.num_letters()
        || tally.iter().map(|&c| c as usize).sum::<usize>() > lat.rack_size()
    {
        return UNPLAYABLE;
    }
    let mut nz: [(usize, u8); MAX_LETTERS] = [(0, 0); MAX_LETTERS];
    let mut m = 0;
    for (t, &c) in tally.iter().enumerate() {
        if c > 0 {
            nz[m] = (t, c);
            m += 1;
        }
    }
    equity::Equity::new(best_split_of(lat, sheet, leave, &nz[..m]))
}

// a sum of draw ways times a rack's best in millipoints, kept exactly: i64
// holds every sum while C(pool, rack_size) times the largest |best| of a rack
// the pool can draw stays below 2^63 (sums_fit), and i128 holds the rest
pub trait ApportionSum: Copy {
    const MAX: i128;

    fn add_ways_times(&mut self, ways: u64, best: i32) -> error::Returns<()>;

    fn add(&mut self, other: Self);

    fn add_times(&mut self, other: Self, times: u64) -> error::Returns<()>;

    // this sum over by, which divides it
    fn divided_exactly(self, by: u64) -> error::Returns<Self>;

    // the mean, this sum over den, rounded half away from zero
    fn mean(self, den: u64) -> error::Returns<i32>;
}

impl ApportionSum for i64 {
    const MAX: i128 = i64::MAX as i128;

    #[inline(always)]
    fn add_ways_times(&mut self, ways: u64, best: i32) -> error::Returns<()> {
        self.add_times(i64::from(best), ways)
    }

    #[inline(always)]
    fn add(&mut self, other: Self) {
        *self += other;
    }

    #[inline(always)]
    fn add_times(&mut self, other: Self, times: u64) -> error::Returns<()> {
        let term = i128::from(other) * i128::from(times);
        *self = Self::try_from(i128::from(*self) + term)?;
        Ok(())
    }

    #[inline(always)]
    fn divided_exactly(self, by: u64) -> error::Returns<Self> {
        Ok(Self::try_from(i128::from(self).divided_exactly(by)?)?)
    }

    #[inline(always)]
    fn mean(self, den: u64) -> error::Returns<i32> {
        rounded_mean(i128::from(self), den)
    }
}

impl ApportionSum for i128 {
    const MAX: i128 = i128::MAX;

    #[inline(always)]
    fn add_ways_times(&mut self, ways: u64, best: i32) -> error::Returns<()> {
        self.add_times(i128::from(best), ways)
    }

    #[inline(always)]
    fn add(&mut self, other: Self) {
        *self += other;
    }

    #[inline(always)]
    fn add_times(&mut self, other: Self, times: u64) -> error::Returns<()> {
        *self = other
            .checked_mul(i128::from(times))
            .and_then(|term| self.checked_add(term))
            .ok_or("apportion sum overflows")?;
        Ok(())
    }

    #[inline(always)]
    fn divided_exactly(self, by: u64) -> error::Returns<Self> {
        let by = i128::from(by);
        if self.checked_rem(by) != Some(0) {
            crate::return_error!("apportion sum does not divide exactly".to_string());
        }
        Ok(self / by)
    }

    #[inline(always)]
    fn mean(self, den: u64) -> error::Returns<i32> {
        rounded_mean(self, den)
    }
}

// num over den rounded half away from zero, as f64::round rounds their
// quotient; den is not 0
#[inline(always)]
fn rounded_mean(num: i128, den: u64) -> error::Returns<i32> {
    let den = i128::from(den);
    let quotient = num
        .checked_div(den)
        .ok_or("apportion mean has a zero denominator")?;
    let rest = num % den;
    let rounded = if 2 * rest.abs() >= den {
        quotient + num.signum()
    } else {
        quotient
    };
    Ok(i32::try_from(rounded)?)
}

// whether T holds every sum the ways of a pool of pool tiles make: at most
// C(pool, rack_size) times most (the largest |best| of a rack it can draw)
// times factor (how much more than its draw ways a full rack's weight can be:
// 1 for the ways alone)
#[inline]
fn sums_fit<T: ApportionSum>(
    pool: u64,
    rack_size: usize,
    most: u64,
    factor: u64,
) -> error::Returns<bool> {
    let ways = n_choose_k(pool, rack_size as u64)?;
    Ok(i128::from(ways)
        .checked_mul(i128::from(most))
        .and_then(|bound| bound.checked_mul(i128::from(factor)))
        .is_some_and(|bound| bound <= T::MAX))
}

// the ways to draw the full rack ridx from unseen (0 when it cannot be), its
// letters and counts written to nz, and how many there are
#[inline]
fn full_rack_ways(
    lat: &MultisetLattice,
    unseen: &[u8],
    ridx: usize,
    r: &mut [u8],
    nz: &mut [(usize, u8)],
) -> error::Returns<(u64, usize)> {
    lat.unrank_in_lattice(ridx, r);
    let mut w = 1u64;
    let mut m = 0;
    for (t, &c) in r.iter().enumerate() {
        if c > 0 {
            nz[m] = (t, c);
            m += 1;
            w = w
                .checked_mul(n_choose_k(u64::from(unseen[t]), u64::from(c))?)
                .ok_or("rack deal count overflows")?;
            if w == 0 {
                break;
            }
        }
    }
    Ok((w, m))
}

#[inline]
pub fn apportion_table<T: ApportionSum>(
    lat: &MultisetLattice,
    best: &[i32],
    unseen: &[u8],
    num: &mut [T],
    den: &mut [u64],
) -> error::Returns<()> {
    // the walk's reads and writes are unchecked: every table is the lattice's
    // size
    assert!(best.len() == lat.len() && num.len() == lat.len() && den.len() == lat.len());
    let n = lat.num_letters();
    let mut r = [0u8; MAX_LETTERS];
    let lo = lat.full_rack_start();
    let mut nz: [(usize, u8); MAX_LETTERS] = [(0, 0); MAX_LETTERS];
    let mut most = 0u64;
    for (ridx, &b) in best.iter().enumerate().skip(lo) {
        if full_rack_ways(lat, unseen, ridx, &mut r[..n], &mut nz)?.0 > 0 {
            most = most.max(u64::from(b.unsigned_abs()));
        }
    }
    let pool = unseen.iter().map(|&c| u64::from(c)).sum();
    if !sums_fit::<T>(pool, lat.rack_size(), most, 1)? {
        crate::return_error!(format!(
            "the sums of a pool of {pool} outgrow the table's type"
        ));
    }

    struct Ctx<'a, T> {
        nz: &'a [(usize, u8)],
        n: usize,
        lat: &'a MultisetLattice,
        w: u64,
        e: i32,
        num: &'a mut [T],
        den: &'a mut [u64],
    }
    impl<T: ApportionSum> Ctx<'_, T> {
        fn rec(&mut self, i: usize, s_s: usize, within_s: u64) -> error::Returns<()> {
            if i == 0 {
                let sr = (self.lat.size_offset[s_s] + within_s) as usize;
                // safety: sr ranks a sub-multiset of a full rack the lattice
                // holds, so it is below lat.len(), the length of num and of
                // den (apportion_table checks it).
                unsafe {
                    self.num
                        .get_unchecked_mut(sr)
                        .add_ways_times(self.w, self.e)?;
                    let den = self.den.get_unchecked_mut(sr);
                    *den = den
                        .checked_add(self.w)
                        .ok_or("apportion deal count overflows")?;
                }
                return Ok(());
            }
            let (t, cnt) = self.nz[i - 1];
            let parts = self.n - 1 - t;
            for cs in 0..=cnt {
                let mut dw = 0u64;
                if t + 1 < self.n {
                    let mut a = s_s + cs as usize;
                    for _ in 0..cs {
                        dw += self.lat.c(a + parts - 1, parts - 1);
                        a -= 1;
                    }
                }
                self.rec(i - 1, s_s + cs as usize, within_s + dw)?;
            }
            Ok(())
        }
    }
    for ridx in lo..lat.len() {
        let (w, m) = full_rack_ways(lat, unseen, ridx, &mut r[..n], &mut nz)?;
        if w == 0 {
            continue;
        }
        // safety: ridx runs over lo..lat.len(), and best's length is lat.len()
        // (checked above).
        let e = unsafe { *best.get_unchecked(ridx) };
        Ctx {
            nz: &nz[..m],
            n,
            lat,
            w,
            e,
            num,
            den,
        }
        .rec(m, 0, 0)?;
    }
    Ok(())
}

// add(idx, t) is the rank of multiset(idx) with one more t, kept index by
// index; by_letter keeps the same ranks letter by letter, for a pass of one
// letter over the lattice, and is empty unless asked for (letter_passes)
pub struct AddTable {
    num_letters: usize,
    add: Vec<u32>,
    by_letter: Vec<u32>,
}

impl AddTable {
    // a table of no lattice, holding no memory
    pub(crate) fn none() -> Self {
        Self {
            num_letters: 0,
            add: Vec::new(),
            by_letter: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn new(lat: &MultisetLattice, letter_passes: bool) -> error::Returns<Self> {
        Self::new_with_threads(lat, crate::parallelism::available(), letter_passes)
    }

    #[inline(always)]
    pub fn new_with_threads(
        lat: &MultisetLattice,
        num_threads: usize,
        letter_passes: bool,
    ) -> error::Returns<Self> {
        let n = lat.num_letters();
        let rows = lat.full_rack_start();
        let mut add = vec![0u32; rows * n];
        let by_letter_threads = num_threads;

        let num_threads = num_threads.max(1).min(rows.max(1));
        let chunk_rows = rows.div_ceil(num_threads);
        let fills = (add.chunks_mut(chunk_rows * n).enumerate()).map(|(ci, add_chunk)| {
            let base = ci * chunk_rows;
            move || {
                let steps = lat.steps();
                let mut tally = vec![0u8; n];
                let mut left = vec![0usize; n];
                let mut after = vec![0usize; n + 1];
                for (j, row) in add_chunk.chunks_exact_mut(n).enumerate() {
                    let idx = base + j;
                    lat.unrank_in_lattice(idx, &mut tally);
                    let size: usize = tally.iter().map(|&c| usize::from(c)).sum();
                    let mut rem = size;
                    for (t, &c) in tally.iter().enumerate().take(n - 1) {
                        left[t] = rem;
                        rem -= usize::from(c);
                    }
                    for t in (0..n - 1).rev() {
                        after[t] = after[t + 1] + steps.of(t, left[t], tally[t].into());
                    }
                    let mut before = lat.size_start(size + 1);
                    for (t, slot) in row.iter_mut().enumerate().take(n - 1) {
                        let c = usize::from(tally[t]);
                        *slot = (before + steps.of(t, left[t] + 1, c + 1) + after[t + 1]) as u32;
                        before += steps.of(t, left[t] + 1, c);
                    }
                    row[n - 1] = (before + after[n]) as u32;
                }
            }
        });
        crate::parallelism::fill_all(fills)?;
        let by_letter = if letter_passes {
            Self::letters(&add, n, by_letter_threads)?
        } else {
            Vec::new()
        };
        Ok(Self {
            num_letters: n,
            add,
            by_letter,
        })
    }

    // the ranks of add (n letters a row) letter by letter, on as many threads
    // (a letter each at most)
    fn letters(add: &[u32], n: usize, num_threads: usize) -> error::Returns<Vec<u32>> {
        let rows = add.len() / n;
        let mut by_letter = vec![0u32; rows * n];
        let per_thread = n.div_ceil(num_threads.max(1));
        let fills =
            (by_letter.chunks_mut((per_thread * rows).max(1)).enumerate()).map(|(ci, letters)| {
                move || {
                    for (j, letter) in letters.chunks_exact_mut(rows).enumerate() {
                        let t = ci * per_thread + j;
                        for (idx, slot) in letter.iter_mut().enumerate() {
                            *slot = add[idx * n + t];
                        }
                    }
                }
            });
        crate::parallelism::fill_all(fills)?;
        Ok(by_letter)
    }

    // for idx below the lattice's full_rack_start() and t below its
    // num_letters (it panics past the table); the rank it returns is always
    // the lattice's, below its len()
    #[inline(always)]
    pub fn add(&self, idx: usize, t: usize) -> usize {
        self.add[idx * self.num_letters + t] as usize
    }

    // add(idx, t) for each t, for idx below the lattice's full_rack_start()
    #[inline(always)]
    pub fn row(&self, idx: usize) -> &[u32] {
        &self.add[idx * self.num_letters..][..self.num_letters]
    }

    // whether it was made for lat: a lattice's letters and its full racks'
    // start fix its rack size, so its every rank
    #[inline(always)]
    fn made_for(&self, lat: &MultisetLattice) -> bool {
        self.num_letters == lat.num_letters()
            && self.add.len() == lat.full_rack_start() * lat.num_letters()
    }

    // add(idx, t) for every idx below the full racks, in order of idx, when
    // the table was made with letter_passes
    #[inline(always)]
    pub fn letter(&self, t: usize) -> Option<&[u32]> {
        let rows = self.add.len() / self.num_letters;
        (!self.by_letter.is_empty()).then(|| &self.by_letter[t * rows..(t + 1) * rows])
    }
}

#[inline]
pub fn subset_max_transform(lat: &MultisetLattice, add: &AddTable, src: &[i32], dst: &mut [i32]) {
    // lift's reads and writes are unchecked: dst is the lattice's size, and
    // add's ranks are the lattice's
    assert!(dst.len() == lat.len() && add.made_for(lat));
    let n = lat.num_letters();
    let lo = lat.full_rack_start();
    dst.copy_from_slice(src);
    // a superset's value at least its subset's
    #[inline(always)]
    fn lift(dst: &mut [i32], idx: usize, sp: usize) {
        // safety: idx runs below full_rack_start(), so below lat.len(), dst's
        // length (subset_max_transform checks it).
        let v = unsafe { *dst.get_unchecked(idx) };
        // safety: sp is one of add's ranks (by letter, or add's own), and add
        // was made for this lattice, so sp is below lat.len(), dst's length
        // (both checked by subset_max_transform).
        let cur = unsafe { dst.get_unchecked_mut(sp) };
        if v > *cur {
            *cur = v;
        }
    }
    for t in 0..n {
        match add.letter(t) {
            Some(to) => {
                for (idx, &sp) in to[..lo].iter().enumerate() {
                    lift(dst, idx, sp as usize);
                }
            }
            None => {
                for idx in 0..lo {
                    lift(dst, idx, add.add(idx, t));
                }
            }
        }
    }
}

// what a letter's count adds to a multiset's rank (MultisetLattice::rank),
// given the letter, the tiles left from it on, and how many of those are it: a
// walk adding a letter at a time ranks as it goes, with no table of ranks to
// read. The last letter adds nothing, its count implied. Also, made with them,
// each letter's step for one of it with one tile left, and for one and two of
// it with two left (scatter_words reads them for every board)
struct RankSteps {
    span: usize, // rack_size + 1, the tiles left or counted
    steps: Vec<usize>,
    k_one: Vec<usize>,
    k_two: Vec<(usize, usize)>,
}

impl RankSteps {
    fn new(pascal: &crate::prob::Pascal, n: usize, rack_size: usize) -> Self {
        let span = rack_size + 1;
        let mut steps = vec![0usize; n * span * span];
        for t in 0..n - 1 {
            let parts = n - 1 - t;
            for rem in 0..span {
                let mut within = 0usize;
                for ct in 1..=rem {
                    within += pascal.binom((rem - (ct - 1)) + parts - 1, parts - 1) as usize;
                    steps[(t * span + rem) * span + ct] = within;
                }
            }
        }
        let mut made = Self {
            span,
            steps,
            k_one: Vec::new(),
            k_two: Vec::new(),
        };
        // only where a rack holds two tiles, as scatter_words reads them only
        // then
        if span > 2 {
            made.k_one = (0..n).map(|u| made.of(u, 1, 1)).collect();
            made.k_two = (0..n)
                .map(|u| (made.of(u, 2, 1), made.of(u, 2, 2)))
                .collect();
        }
        made
    }

    // the rank letter t adds with rem tiles left for it on, ct of them t
    #[inline(always)]
    fn of(&self, t: usize, rem: usize, ct: usize) -> usize {
        self.steps[(t * self.span + rem) * self.span + ct]
    }
}

#[inline]
fn scatter_words(
    lat: &MultisetLattice,
    sheet: &[i32],
    leave: &[i32],
    unseen: &[u8],
    best: &mut [i32],
) {
    let n = lat.num_letters();
    let rack_size = lat.rack_size();
    let steps = lat.steps();

    // a rack R is a played P with a kept K. The walk picks K a letter at a
    // time and ranks K and R as it goes. At a letter, R's count is P's plus
    // K's, and the tiles left for R from it on are P's from it on (p_rest)
    // plus K's not yet picked; once K is whole, P's later letters add p_tail
    // to R's rank
    struct Ctx<'a> {
        sp_val: i32,
        n: usize,
        steps: &'a RankSteps,
        p_tally: &'a [u8],
        p_rest: &'a [usize],
        p_tail: &'a [usize],
        leave: &'a [i32],
        avail: &'a [u8],
        suffix_cap: &'a [u32],
        k_one: &'a [usize],
        one: &'a [usize],
        c0: &'a [usize],
        letters: &'a [u8],
        from: &'a [u8],
        k_two: &'a [(usize, usize)],
        two: &'a [(usize, usize)],
        c0_two: &'a [usize],
        best: &'a mut [i32],
    }
    impl Ctx<'_> {
        // the rest of K from letter t on, with remaining tiles (at least one)
        // still to pick. At each letter K takes none and the loop moves on, or
        // it takes some: enough to make it whole (its rack is offered), or
        // fewer (the walk goes on at the next letter)
        fn rec_k(&mut self, mut t: usize, remaining: usize, k_idx: usize, mut r_idx: usize) {
            while t < self.n && (self.suffix_cap[t] as usize) >= remaining {
                let rem_r = self.p_rest[t] + remaining;
                let pt = self.p_tally[t] as usize;
                let cap = (self.avail[t] as usize).min(remaining);
                for c in 1..=cap {
                    let k = k_idx + self.steps.of(t, remaining, c);
                    let r = r_idx + self.steps.of(t, rem_r, pt + c);
                    if c == remaining {
                        self.offer(k, r + self.p_tail[t + 1]);
                    } else if c + 1 == remaining {
                        self.last_one(t + 1, k, r);
                    } else if c + 2 == remaining {
                        self.last_two(t + 1, k, r);
                    } else {
                        self.rec_k(t + 1, remaining - c, k, r);
                    }
                }
                r_idx += self.steps.of(t, rem_r, pt);
                t += 1;
            }
        }

        // K one tile short from letter t on: each letter u from t on that the
        // pool still holds completes it. R's rank gains c0[u] - c0[t] for the
        // letters before u, which K takes none of, and one[u] from u on
        #[inline(always)]
        fn last_one(&mut self, t: usize, k_idx: usize, r_idx: usize) {
            let (letters, k_one, one) = (self.letters, self.k_one, self.one);
            let base = r_idx.wrapping_sub(self.c0[t]);
            for &u in &letters[self.from[t] as usize..] {
                let u = u as usize;
                self.offer(k_idx + k_one[u], base.wrapping_add(one[u]));
            }
        }

        // K two tiles short from letter t on: each letter u from t on that the
        // pool still holds takes one of them, the rest of K then one short, or
        // both when the pool holds two
        #[inline(always)]
        fn last_two(&mut self, t: usize, k_idx: usize, r_idx: usize) {
            let (letters, k_two, two) = (self.letters, self.k_two, self.two);
            let base = r_idx.wrapping_sub(self.c0_two[t]);
            for &u in &letters[self.from[t] as usize..] {
                let u = u as usize;
                let (k_once, k_twice) = k_two[u];
                let (r_once, r_twice) = two[u];
                self.last_one(u + 1, k_idx + k_once, base.wrapping_add(r_once));
                if self.avail[u] >= 2 {
                    self.offer(k_idx + k_twice, base.wrapping_add(r_twice));
                }
            }
        }

        // the rack P + K at r is worth at least P's play with K kept
        #[inline(always)]
        fn offer(&mut self, k_idx: usize, r: usize) {
            let cand = self.sp_val + self.leave[k_idx];
            let cur = &mut self.best[r];
            if cand > *cur {
                *cur = cand;
            }
        }
    }
    let mut p_tally = [0u8; MAX_LETTERS];
    let mut avail = [0u8; MAX_LETTERS];
    let mut suffix_cap = [0u32; MAX_LETTERS + 1];
    let mut p_rest = [0usize; MAX_LETTERS + 1];
    let mut p_tail = [0usize; MAX_LETTERS + 1];
    let (k_one, k_two) = (&steps.k_one, &steps.k_two);
    let mut two = [(0usize, 0usize); MAX_LETTERS];
    let mut c0_two = [0usize; MAX_LETTERS + 1];
    let mut one = [0usize; MAX_LETTERS];
    let mut c0 = [0usize; MAX_LETTERS + 1];
    let mut letters = [0u8; MAX_LETTERS];
    let mut from = [0u8; MAX_LETTERS + 1];

    for pj in 1..lat.len() {
        // safety: pj runs below lat.len(), sheet's length (apportion_fused,
        // the only caller, checks it).
        let sp_val = unsafe { *sheet.get_unchecked(pj) };
        if sp_val <= 0 {
            continue;
        }
        lat.unrank_in_lattice(pj, &mut p_tally[..n]);
        let psize: usize = p_tally[..n].iter().map(|&c| c as usize).sum();
        let krem = rack_size - psize;

        for t in 0..n {
            avail[t] = unseen[t].saturating_sub(p_tally[t]);
        }
        suffix_cap[n] = 0;
        p_rest[n] = 0;
        p_tail[n] = 0;
        for t in (0..n).rev() {
            suffix_cap[t] = suffix_cap[t + 1] + u32::from(avail[t]).min(krem as u32);
            p_rest[t] = p_rest[t + 1] + p_tally[t] as usize;
            p_tail[t] = p_tail[t + 1] + steps.of(t, p_rest[t], p_tally[t] as usize);
        }
        // for K one tile short (last_one): which letters the pool still holds,
        // and what R's rank gains by each
        let mut held = 0;
        if krem > 0 {
            let mut taken_none = 0;
            for t in 0..n {
                from[t] = held as u8;
                c0[t] = taken_none;
                let (rem_r, pt) = (p_rest[t] + 1, p_tally[t] as usize);
                if avail[t] > 0 {
                    one[t] = taken_none + steps.of(t, rem_r, pt + 1) + p_tail[t + 1];
                    letters[held] = t as u8;
                    held += 1;
                }
                taken_none += steps.of(t, rem_r, pt);
            }
            from[n] = held as u8;
            c0[n] = taken_none;
        }
        // for K two tiles short (last_two): what R's rank gains by one or two
        // of each letter the pool still holds
        if krem > 1 {
            let mut taken_none = 0;
            for t in 0..n {
                c0_two[t] = taken_none;
                let (rem_r, pt) = (p_rest[t] + 2, p_tally[t] as usize);
                if avail[t] > 0 {
                    two[t] = (
                        taken_none + steps.of(t, rem_r, pt + 1),
                        if avail[t] > 1 {
                            taken_none + steps.of(t, rem_r, pt + 2) + p_tail[t + 1]
                        } else {
                            0
                        },
                    );
                }
                taken_none += steps.of(t, rem_r, pt);
            }
            c0_two[n] = taken_none;
        }
        let mut ctx = Ctx {
            sp_val,
            n,
            steps,
            p_tally: &p_tally,
            p_rest: &p_rest,
            p_tail: &p_tail,
            leave,
            avail: &avail,
            suffix_cap: &suffix_cap,
            k_one,
            one: &one,
            c0: &c0,
            letters: &letters[..held],
            from: &from,
            k_two,
            two: &two,
            c0_two: &c0_two,
            best: &mut *best,
        };
        let r_idx = lat.size_start(rack_size);
        if krem == 0 {
            ctx.offer(lat.size_start(0), r_idx + p_tail[0]);
        } else if krem == 1 {
            ctx.last_one(0, lat.size_start(1), r_idx);
        } else if krem == 2 {
            ctx.last_two(0, lat.size_start(2), r_idx);
        } else {
            ctx.rec_k(0, krem, lat.size_start(krem), r_idx);
        }
    }
}

pub struct ApportionBoard<'a> {
    pub sheet: &'a [i32],
    pub leave: &'a [i32],
    pub leave_max: &'a [i32], // subset_max_transform of leave
    pub unseen: &'a [u8],
}

// where a board's apportioning goes: each multiset's sums of its full racks'
// bests and deals, below the full racks (num, den: full_rack_start() long);
// each full rack's deals (ways: the rest of the lattice long), its best then
// in maxsheet, so a full rack's mean is its best
pub struct ApportionOut<'a, T> {
    pub num: &'a mut [T],
    pub den: &'a mut [u64],
    pub ways: &'a mut [u64],
}

// where a board's completions go: num and den as in ApportionOut; and whether
// each full rack is drawn at all (drawn: a bit each, drawn_len long)
pub struct CompletionsOut<'a, T> {
    pub num: &'a mut [T],
    pub den: &'a mut [u64],
    pub drawn: &'a mut [u64],
}

pub fn drawn_len(lat: &MultisetLattice) -> usize {
    (lat.len() - lat.full_rack_start()).div_ceil(64)
}

pub struct ApportionMode {
    pub zeta: bool,
    pub null_leave: bool,
    pub scatter: bool,
}

// false, with nothing summed into num and den, when T cannot hold the board's
// sums (sums_fit); the ways and the full racks' bests are made either way
#[inline]
pub fn apportion_fused<T: ApportionSum>(
    lat: &MultisetLattice,
    add: &AddTable,
    board: &ApportionBoard,
    out: ApportionOut<T>,
    maxsheet: &mut [i32],
    mode: ApportionMode,
) -> error::Returns<bool> {
    apportion_fused_with::<T, false>(lat, add, board, out, maxsheet, mode)
}

// the shorter leaves' means use the draws conditioned on those tiles being
// held already. A positive denominator marks a leave some full rack drawn from
// the pool holds
#[inline]
pub fn apportion_fused_completions<T: ApportionSum>(
    lat: &MultisetLattice,
    add: &AddTable,
    board: &ApportionBoard,
    out: CompletionsOut<T>,
    maxsheet: &mut [i32],
    mode: ApportionMode,
) -> error::Returns<bool> {
    let CompletionsOut { num, den, drawn } = out;
    assert!(drawn.len() == drawn_len(lat));
    let ways = drawn;
    apportion_fused_with::<T, true>(
        lat,
        add,
        board,
        ApportionOut { num, den, ways },
        maxsheet,
        mode,
    )
}

#[inline]
fn apportion_fused_with<T: ApportionSum, const COMPLETIONS: bool>(
    lat: &MultisetLattice,
    add: &AddTable,
    board: &ApportionBoard,
    out: ApportionOut<T>,
    maxsheet: &mut [i32],
    mode: ApportionMode,
) -> error::Returns<bool> {
    let ApportionBoard {
        sheet,
        leave,
        leave_max,
        unseen,
    } = *board;
    let ApportionMode {
        zeta,
        null_leave,
        scatter,
    } = mode;
    // the walks' reads are unchecked: every table is the lattice's size, and
    // add's ranks are the lattice's
    assert!(
        sheet.len() == lat.len()
            && leave.len() == lat.len()
            && maxsheet.len() == lat.len()
            && add.made_for(lat)
    );
    let n = lat.num_letters();

    let subset_max = null_leave && zeta;
    let scatter_active = scatter && !null_leave && zeta;
    if subset_max {
        subset_max_transform(lat, add, sheet, maxsheet);
    } else if scatter_active {
        maxsheet.copy_from_slice(leave_max);
        scatter_words(lat, sheet, leave, unseen, maxsheet);
    }
    let best_from_maxsheet = subset_max || scatter_active;

    let rack_size = lat.rack_size();

    let mut suffix_cap = [0u32; MAX_LETTERS + 1];
    for t in (0..n).rev() {
        suffix_cap[t] = suffix_cap[t + 1] + u32::from(unseen[t]).min(rack_size as u32);
    }
    struct Ctx<'a, T> {
        n: usize,
        unseen: &'a [u8],
        suffix_cap: &'a [u32],
        add: &'a AddTable,
        sheet: &'a [i32],
        leave: &'a [i32],
        num: &'a mut [T],
        den: &'a mut [u64],
        ways: &'a mut [u64],
        lo: usize,
        best_from_maxsheet: bool,
        maxsheet: &'a mut [i32],
        nz: &'a mut [(usize, u8)],
        most: u64, // the largest |best| of a rack drawn
    }
    impl<T: ApportionSum> Ctx<'_, T> {
        fn rec_max(&self, i: usize, p_idx: usize, k_idx: usize, best: &mut i32) {
            if i == 0 {
                // safety: p_idx and k_idx rank the played P and the kept K of
                // a full rack R, built up from 0 by add, whose ranks are the
                // lattice's; so each is below lat.len(), the length of sheet
                // and of leave (apportion_fused checks both).
                let v = unsafe { *self.sheet.get_unchecked(p_idx) }
                    + unsafe { *self.leave.get_unchecked(k_idx) };
                if v > *best {
                    *best = v;
                }
                return;
            }
            let (t, cnt) = self.nz[i - 1];

            let mut pk = p_idx;
            for cp in 0..=cnt {
                let mut kk = k_idx;
                for _ in 0..(cnt - cp) {
                    kk = self.add.add(kk, t);
                }
                self.rec_max(i - 1, pk, kk, best);
                if cp < cnt {
                    pk = self.add.add(pk, t);
                }
            }
        }

        fn apportion_rec<const COMPLETIONS: bool>(
            &mut self,
            i: usize,
            s_idx: usize,
            w: u64,
            best: i32,
        ) -> error::Returns<()> {
            if i == 0 {
                // the full rack itself keeps its share as its deals (ways)
                if s_idx < self.lo {
                    self.num[s_idx].add_ways_times(w, best)?;
                    self.den[s_idx] = self.den[s_idx]
                        .checked_add(w)
                        .ok_or("apportion deal count overflows")?;
                }
                return Ok(());
            }
            let (t, cnt) = self.nz[i - 1];
            let mut idx = s_idx;
            let mut binom = 1u64;
            for cs in 0..=cnt {
                // cs physical copies of this letter are kept, so the total
                // weight at a leave S differs from its completion draw count
                // only by the fixed number of ways to set S aside
                let ways = w
                    .checked_mul(binom)
                    .ok_or("apportion deal count overflows")?;
                self.apportion_rec::<COMPLETIONS>(i - 1, idx, ways, best)?;
                if cs < cnt {
                    idx = self.add.add(idx, t);
                    if COMPLETIONS {
                        binom = choose_next(binom, u64::from(cnt - cs), u64::from(cs) + 1)?;
                    }
                }
            }
            Ok(())
        }

        // each full rack the pool can draw, its draw ways w: SUM false finds
        // its best (into maxsheet) and its ways, SUM true sums them into its
        // subracks (apportion_rec)
        fn enum_drawable<const SUM: bool, const COMPLETIONS: bool>(
            &mut self,
            t: usize,
            remaining: usize,
            w: u64,
            idx: usize,
            m: usize,
        ) -> error::Returns<()> {
            if remaining == 0 {
                if SUM {
                    let best = self.maxsheet[idx];
                    self.apportion_rec::<COMPLETIONS>(m, 0, w, best)?;
                    return Ok(());
                }
                let best = if self.best_from_maxsheet {
                    // safety: idx ranks a full rack, built up from 0 by add,
                    // whose ranks are the lattice's; so it is below lat.len(),
                    // maxsheet's length (apportion_fused checks it).
                    unsafe { *self.maxsheet.get_unchecked(idx) }
                } else {
                    let mut b = UNPLAYABLE.raw();
                    self.rec_max(m, 0, 0, &mut b);
                    self.maxsheet[idx] = b;
                    b
                };
                // the full rack's deals beside its best, as the sums below it
                // read it (fold_full)
                if COMPLETIONS {
                    let at = idx - self.lo;
                    self.ways[at / 64] |= 1 << (at % 64);
                } else {
                    self.ways[idx - self.lo] = w;
                }
                self.most = self.most.max(u64::from(best.unsigned_abs()));
                return Ok(());
            }
            if t == self.n || (self.suffix_cap[t] as usize) < remaining {
                return Ok(());
            }

            self.enum_drawable::<SUM, COMPLETIONS>(t + 1, remaining, w, idx, m)?;

            let nt = u64::from(self.unseen[t]);
            let cap = nt.min(remaining as u64);
            let mut binom = 1u64;
            let mut idx_c = idx;
            for c in 1..=cap {
                binom = choose_next(binom, nt - c + 1, c)?;
                idx_c = self.add.add(idx_c, t);
                self.nz[m] = (t, c as u8);
                self.enum_drawable::<SUM, COMPLETIONS>(
                    t + 1,
                    remaining - c as usize,
                    w.checked_mul(binom).ok_or("rack deal count overflows")?,
                    idx_c,
                    m + 1,
                )?;
            }
            Ok(())
        }

        // each multiset's sums over its supersets, a letter at a time: those
        // one tile short of a full rack (short on) from the full racks' deals
        // and bests, the rest from the sums. A letter the pool lacks is in no
        // rack drawn from it: its pass would add nothing, so it is skipped
        #[inline]
        fn fold_zeta(&mut self, short: usize) -> error::Returns<()> {
            let (add, lo) = (self.add, self.lo);
            for t in 0..self.n {
                if self.unseen[t] == 0 {
                    continue;
                }
                match add.letter(t) {
                    Some(to) => {
                        for (idx, &sp) in (short..lo).zip(&to[short..lo]).rev() {
                            self.fold_full(idx, sp as usize)?;
                        }
                        for (idx, &sp) in to[..short].iter().enumerate().rev() {
                            self.fold_one(idx, sp as usize)?;
                        }
                    }
                    None => {
                        for idx in (short..lo).rev() {
                            self.fold_full(idx, add.add(idx, t))?;
                        }
                        for idx in (0..short).rev() {
                            self.fold_one(idx, add.add(idx, t))?;
                        }
                    }
                }
            }
            Ok(())
        }

        // a multiset's sums gain those of its superset sp, a full rack: its
        // best for each of its deals
        #[inline(always)]
        fn fold_full(&mut self, idx: usize, sp: usize) -> error::Returns<()> {
            let w = self.ways[sp - self.lo];
            self.num[idx].add_ways_times(w, self.maxsheet[sp])?;
            self.den[idx] = self.den[idx]
                .checked_add(w)
                .ok_or("apportion deal count overflows")?;
            Ok(())
        }

        // a multiset's sums gain those of its superset sp, short of a full
        // rack
        #[inline(always)]
        fn fold_one(&mut self, idx: usize, sp: usize) -> error::Returns<()> {
            let (sn, sd) = (self.num[sp], self.den[sp]);
            self.num[idx].add(sn);
            self.den[idx] = self.den[idx]
                .checked_add(sd)
                .ok_or("apportion deal count overflows")?;
            Ok(())
        }
    }
    let mut nz = [(0usize, 0u8); MAX_LETTERS];
    let mut ctx = Ctx {
        n,
        unseen,
        suffix_cap: &suffix_cap,
        add,
        sheet,
        leave,
        num: out.num,
        den: out.den,
        ways: out.ways,
        lo: lat.full_rack_start(),
        best_from_maxsheet,
        maxsheet,
        nz: &mut nz,
        most: 0,
    };
    ctx.enum_drawable::<false, COMPLETIONS>(0, rack_size, 1, 0, 0)?;
    let pool = unseen.iter().map(|&c| u64::from(c)).sum();
    // how much more than its draw ways a full rack's weight at a leave can be:
    // the ways to set the leave aside within the rack (apportion_rec), or the
    // tiles left to complete it, which the zeta sums are divided by
    // (fill_completion_sums)
    let factor = if !COMPLETIONS {
        1
    } else if zeta {
        rack_size as u64
    } else {
        n_choose_k(rack_size as u64, rack_size as u64 / 2)?
    };
    if !sums_fit::<T>(pool, rack_size, ctx.most, factor)? {
        return Ok(false);
    }
    if !zeta {
        ctx.enum_drawable::<true, COMPLETIONS>(0, rack_size, 1, 0, 0)?;
    } else if !COMPLETIONS {
        ctx.fold_zeta(lat.size_start(rack_size.saturating_sub(1)))?;
    } else if suffix_cap[0] as usize >= rack_size {
        fill_completion_sums(lat, add, ctx.maxsheet, unseen, ctx.num, ctx.den)?;
    }
    Ok(true)
}

// each shorter leave S's sums over its completions, for a pool that can fill a
// full rack: den the ways to draw the rack's other tiles from the pool less S,
// C(pool - |S|, rack_size - |S|), and num those ways times each full rack's
// best (bests). Worked from longer leaves to shorter ones: each next tile t,
// one of the pool's u_t - s_t left, leads to S + t, and their sums count each
// completion of S rack_size - |S| times, a factor divided out exactly. A leave
// the pool cannot hold keeps 0 in both
#[inline]
fn fill_completion_sums<T: ApportionSum>(
    lat: &MultisetLattice,
    add: &AddTable,
    bests: &[i32],
    pool: &[u8],
    num: &mut [T],
    den: &mut [u64],
) -> error::Returns<()> {
    let full_start = lat.full_rack_start();
    let rack_size = lat.rack_size();
    assert!(
        num.len() == full_start
            && den.len() == full_start
            && bests.len() == lat.len()
            && pool.len() == lat.num_letters()
            && add.made_for(lat)
    );
    let pool_size: u64 = pool.iter().map(|&c| u64::from(c)).sum();
    let mut tally = vec![0u8; lat.num_letters()];
    for idx in (0..full_start).rev() {
        lat.unrank_in_lattice(idx, &mut tally);
        if tally.iter().zip(pool).any(|(&s, &p)| s > p) {
            continue;
        }
        let kept: usize = tally.iter().map(|&c| c as usize).sum();
        for (t, (&p, &s)) in pool.iter().zip(&tally).enumerate() {
            let count = u64::from(p - s);
            if count != 0 {
                let next = add.add(idx, t);
                if next >= full_start {
                    num[idx].add_ways_times(count, bests[next])?;
                } else {
                    let sums = num[next];
                    num[idx].add_times(sums, count)?;
                }
            }
        }
        num[idx] = num[idx].divided_exactly((rack_size - kept) as u64)?;
        den[idx] = n_choose_k(pool_size - kept as u64, (rack_size - kept) as u64)?;
    }
    Ok(())
}

struct DrawCtx<'a> {
    n: usize,
    pool: &'a [u8],
    suffix_cap: &'a [u32],
    add: &'a AddTable,
    best: &'a [i32],
}
impl DrawCtx<'_> {
    fn aggregate(
        &self,
        t: usize,
        remaining: usize,
        w: f64,
        ridx: usize,
        num: &mut f64,
        den: &mut f64,
    ) {
        if remaining == 0 {
            // safety: ridx is the start dynamic_leave_value was given (below
            // lat.len(), it checks) or one of add's ranks, the lattice's; so
            // it is below lat.len(), best's length (it checks that too).
            let b = f64::from(unsafe { *self.best.get_unchecked(ridx) });
            *num += w * b;
            *den += w;
            return;
        }
        if t == self.n || (self.suffix_cap[t] as usize) < remaining {
            return;
        }
        self.aggregate(t + 1, remaining, w, ridx, num, den);
        let nt = self.pool[t] as usize;
        let cap = nt.min(remaining);
        let mut binom = 1.0f64;
        let mut idx = ridx;
        for c in 1..=cap {
            binom = binom * (nt - c + 1) as f64 / c as f64;
            idx = self.add.add(idx, t);
            self.aggregate(t + 1, remaining - c, w * binom, idx, num, den);
        }
    }
}

#[cfg(test)]
#[inline]
pub fn leave_value_by_draw(
    lat: &MultisetLattice,
    best: &[i32],
    unseen: &[u8],
    s_tally: &[u8],
) -> error::Returns<equity::Equity> {
    // the walk's reads of best are unchecked: it is the lattice's size
    assert_eq!(best.len(), lat.len());
    let n = lat.num_letters();

    for t in 0..n {
        if s_tally[t] > unseen[t] {
            return Ok(UNPLAYABLE);
        }
    }
    let s_size: usize = s_tally.iter().map(|&c| c as usize).sum();
    let draw = lat
        .rack_size()
        .checked_sub(s_size)
        .ok_or("leave holds more than a full rack")?;
    let mut num: i128 = 0;
    let mut den: i128 = 0;
    let mut d = [0u8; MAX_LETTERS];
    let mut r = [0u8; MAX_LETTERS];

    struct Ctx<'a> {
        n: usize,
        lat: &'a MultisetLattice,
        best: &'a [i32],
        unseen: &'a [u8],
        s_tally: &'a [u8],
        d: &'a mut [u8],
        r: &'a mut [u8],
        num: &'a mut i128,
        den: &'a mut i128,
    }
    impl Ctx<'_> {
        fn rec(&mut self, pos: usize, remaining: usize) -> error::Returns<()> {
            if pos == self.n {
                if remaining != 0 {
                    return Ok(());
                }
                let mut w: i128 = 1;
                for t in 0..self.n {
                    let ways = n_choose_k(
                        u64::from(self.unseen[t] - self.s_tally[t]),
                        u64::from(self.d[t]),
                    )?;
                    w = w
                        .checked_mul(i128::from(ways))
                        .ok_or("rack deal count overflows")?;
                    if w == 0 {
                        return Ok(());
                    }
                }
                for t in 0..self.n {
                    self.r[t] = self.s_tally[t] + self.d[t];
                }
                let ri = self.lat.rank_in_lattice(&self.r[..self.n]);
                if ri == !0 {
                    return Ok(());
                }
                // safety: rank gives !0 for a tally the lattice does not hold,
                // and otherwise its rank, below lat.len(), best's length
                // (checked above).
                let contribution = w
                    .checked_mul(i128::from(unsafe { *self.best.get_unchecked(ri as usize) }))
                    .ok_or("apportion sum overflows")?;
                *self.num = self
                    .num
                    .checked_add(contribution)
                    .ok_or("apportion sum overflows")?;
                *self.den = self
                    .den
                    .checked_add(w)
                    .ok_or("apportion deal count overflows")?;
                return Ok(());
            }
            let hi = remaining.min(self.unseen[pos] as usize);
            for c in 0..=hi {
                self.d[pos] = c as u8;
                self.rec(pos + 1, remaining - c)?;
            }
            self.d[pos] = 0;
            Ok(())
        }
    }
    Ctx {
        n,
        lat,
        best,
        unseen,
        s_tally,
        d: &mut d,
        r: &mut r,
        num: &mut num,
        den: &mut den,
    }
    .rec(0, draw)?;
    if den == 0 {
        Ok(UNPLAYABLE)
    } else {
        Ok(equity::Equity::new(i32::try_from(num / den)?))
    }
}

#[inline]
pub fn dynamic_leave_value(
    lat: &MultisetLattice,
    add: &AddTable,
    full_v: &[i32],
    pool: &[u8],
    s_ridx: usize,
    draw: usize,
) -> equity::Equity {
    // the walk's reads of full_v are unchecked: it is the lattice's size, and
    // the walk starts at one of the lattice's ranks and adds by add's
    assert!(full_v.len() == lat.len() && s_ridx < lat.len() && add.made_for(lat));
    let n = lat.num_letters();
    let rack_size = lat.rack_size();
    let mut suffix_cap = [0u32; MAX_LETTERS + 1];
    for t in (0..n).rev() {
        suffix_cap[t] = suffix_cap[t + 1] + u32::from(pool[t]).min(rack_size as u32);
    }
    let (mut num, mut den) = (0.0f64, 0.0f64);
    DrawCtx {
        n,
        pool,
        suffix_cap: &suffix_cap,
        add,
        best: full_v,
    }
    .aggregate(0, draw, 1.0, s_ridx, &mut num, &mut den);
    if den > 0.0 {
        equity::Equity::new((num / den) as i32)
    } else {
        UNPLAYABLE
    }
}

#[inline]
pub fn fill_lattice_leaves(
    lat: &MultisetLattice,
    out: &mut [i32],
    value_of: impl Fn(&[u8]) -> i32,
) {
    let mut tally = vec![0u8; lat.num_letters()];
    for (idx, slot) in out.iter_mut().enumerate() {
        lat.unrank_in_lattice(idx, &mut tally);
        *slot = value_of(&tally);
    }
}

// fill_lattice_leaves with klv.leave_value_from_tally, from one walk of the
// leaves' graph in place of one lookup a tally: every tally the graph lacks is
// 0
#[inline]
pub fn fill_lattice_klv_leaves<L: crate::kwg::Node>(
    lat: &MultisetLattice,
    out: &mut [i32],
    klv: &crate::klv::Klv<L>,
) {
    assert!(out.len() == lat.len());
    out.fill(0);
    klv.for_each_tally_leave(lat.num_letters(), |tally, value| {
        let ri = lat.rank_in_lattice(tally);
        if ri != !0 {
            out[ri as usize] = value;
        }
    });
}

#[inline]
pub fn full_rack_values<L: crate::kwg::Node>(
    lat: &MultisetLattice,
    klv: &crate::klv::Klv<L>,
) -> crate::error::Returns<Vec<i32>> {
    let mut full_v = lat.dense(0i32)?;
    fill_lattice_klv_leaves(lat, &mut full_v, klv);
    Ok(full_v)
}

#[inline]
pub fn rollout_pool_klv<L: crate::kwg::Node>(
    lat: &MultisetLattice,
    add: &AddTable,
    full_v: &[i32],
    klv: &crate::klv::Klv<L>,
    pool: &[u8],
) -> crate::error::Returns<crate::klv::Klv<L>> {
    let value = dynamic_leaves_of_pool(lat, add, full_v, pool)?;
    let baseline = value[0];
    Ok(klv.revalued(lat.num_letters(), |tally, leave| {
        let Ok(ridx) = lat.rank(tally) else {
            return leave;
        };
        match value.get(ridx as usize) {
            Some(&v) if ridx != !0 && v.is_finite() && baseline.is_finite() => {
                (v - baseline).round() as i32
            }
            _ => leave,
        }
    }))
}

// each multiset's value once the tiles still to draw come from the pool less
// itself, one draw at a time from the full racks down; NaN where the pool
// cannot hold it.
#[inline]
pub fn dynamic_leaves_of_pool(
    lat: &MultisetLattice,
    add: &AddTable,
    full_v: &[i32],
    pool: &[u8],
) -> crate::error::Returns<Vec<f64>> {
    let n = lat.num_letters();
    let full_start = lat.full_rack_start();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let mut value = lat.dense(f64::NAN)?;
    let mut tally = vec![0u8; n];
    for idx in (0..lat.len()).rev() {
        lat.unrank_into(idx, &mut tally)?;
        if tally.iter().zip(pool).any(|(&s, &p)| s > p) {
            continue;
        }
        let size: usize = tally.iter().map(|&c| c as usize).sum();
        let left = pool_size - size;
        if idx >= full_start || left == 0 {
            value[idx] = f64::from(full_v[idx]);
            continue;
        }
        let mut sum = 0.0;
        for t in 0..n {
            let r = pool[t] - tally[t];
            if r != 0 {
                sum += f64::from(r) * value[add.add(idx, t)];
            }
        }
        value[idx] = sum / left as f64;
    }
    Ok(value)
}

#[inline]
fn n_choose_k(n: u64, k: u64) -> error::Returns<u64> {
    if k > n {
        return Ok(0);
    }
    let mut ways = 1;
    for i in 0..k.min(n - k) {
        ways = choose_next(ways, n - i, i + 1)?;
    }
    Ok(ways)
}

#[inline(always)]
fn choose_next(ways: u64, factor: u64, divisor: u64) -> error::Returns<u64> {
    Ok(u64::try_from(
        u128::from(ways) * u128::from(factor) / u128::from(divisor),
    )?)
}

// a letter that a play places: the letter, where its tiles start among those
// placed, how many they are, and how many of them must be blanks
type Run = (usize, usize, usize, usize);

// the working arrays of record_blank_variants, kept from one play to the next:
// a play fills what it reads, but for the first of each
pub struct BlankScratch<'a> {
    runs: [Run; MAX_LETTERS],
    chain_rank: [usize; MAX_LETTERS + 1],
    chain_drop: [i32; MAX_LETTERS + 1],
    one_rank: [usize; MAX_LETTERS + 1],
    last_rank: [usize; MAX_LETTERS],
    last_drop: [i32; MAX_LETTERS],
    num_below: [usize; MAX_LETTERS + 1],
    floors: &'a mut [(u8, i32)],
    taken: [usize; MAX_LETTERS],
    pub at: Option<usize>,
}

impl<'a> BlankScratch<'a> {
    #[inline(always)]
    pub fn floor(&self, at: usize) -> i32 {
        self.floors[at].1
    }

    #[inline(always)]
    pub fn new(floors: &'a mut [(u8, i32)]) -> Self {
        Self {
            runs: [(0, 0, 0, 0); MAX_LETTERS],
            chain_rank: [0; MAX_LETTERS + 1],
            chain_drop: [0; MAX_LETTERS + 1],
            one_rank: [0; MAX_LETTERS + 1],
            last_rank: [0; MAX_LETTERS],
            last_drop: [0; MAX_LETTERS],
            num_below: [0; MAX_LETTERS + 1],
            floors,
            taken: [0; MAX_LETTERS],
            at: None,
        }
    }
}

// sort_placed of more tiles than its network takes
#[cold]
#[inline(never)]
fn sort_many(placed: &mut [(u8, i32)]) {
    placed.sort_unstable();
}

// placed in order, by letter and then by delta: as sort_unstable, but a rack's
// worth of tiles go through a sorting network on one key each
#[inline(always)]
fn sort_placed(placed: &mut [(u8, i32)]) {
    const NETWORK: [(usize, usize); 19] = [
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (2, 4),
        (3, 5),
        (1, 4),
        (3, 6),
        (1, 2),
        (3, 4),
        (5, 6),
    ];
    const WIDTH: usize = 8;
    if placed.len() > WIDTH {
        return sort_many(placed);
    }
    let mut keys = [u64::MAX; WIDTH];
    // a key holds the letter above delta with its sign bit (i32::MIN)
    // flipped, which puts the deltas in signed order as unsigned numbers; the
    // flip is undone when the keys are put back
    for (key, &(letter, delta)) in keys.iter_mut().zip(placed.iter()) {
        *key = (u64::from(letter) << 32) | u64::from((delta ^ i32::MIN) as u32);
    }
    for (a, b) in NETWORK {
        let (low, high) = (keys[a].min(keys[b]), keys[a].max(keys[b]));
        keys[a] = low;
        keys[b] = high;
    }
    for (slot, &key) in placed.iter_mut().zip(&keys) {
        *slot = ((key >> 32) as u8, key as i32 ^ i32::MIN);
    }
}

// the rank of the n tiles that runs hold, apart from the plays that know it
#[inline(never)]
fn rank_of_runs(steps: &RankSteps, runs: &[Run], (size_start, n): (usize, usize)) -> usize {
    let mut at = size_start;
    let mut left = n;
    for &(letter, _, count, _) in runs {
        at += steps.of(letter, left, count);
        left -= count;
    }
    at
}

#[inline]
pub fn record_blank_variants<const FLOORED: bool>(
    lat: &MultisetLattice,
    sheet: &mut [i32],
    real_score: equity::Equity,
    placed: &mut [(u8, i32)],
    unseen_tally: &[u8],
    num_blanks_eff: usize,
    scratch: &mut BlankScratch,
) -> crate::error::Returns<()> {
    let n = placed.len();
    if n == 0 {
        return Ok(());
    }
    let rack_size = lat.rack_size();
    if n > rack_size {
        return Ok(());
    }

    sort_placed(placed);

    let BlankScratch {
        runs,
        chain_rank,
        chain_drop,
        one_rank,
        last_rank,
        last_drop,
        num_below,
        floors,
        taken,
        at,
    } = scratch;
    let mut num_runs = 0;
    let mut total_forced = 0usize;
    let mut i = 0;
    while i < n {
        let letter = placed[i].0;
        let start = i;
        let mut cheapest = 0i32;
        while i < n && placed[i].0 == letter {
            cheapest += placed[i].1;
            placed[i].1 = cheapest;
            i += 1;
        }
        let count = i - start;
        let real_avail = (unseen_tally[letter as usize] as usize).min(rack_size);
        let forced = count.saturating_sub(real_avail);
        total_forced += forced;
        runs[num_runs] = (usize::from(letter), start, count, forced);
        num_runs += 1;
    }
    if total_forced > num_blanks_eff {
        return Ok(());
    }
    let leftover = num_blanks_eff - total_forced;
    let steps = lat.steps();
    let size_start = lat.size_start(n);

    let floor_at = (FLOORED && total_forced == 0).then(|| match at.take() {
        Some(at) => at,
        None => rank_of_runs(steps, &runs[..num_runs], (size_start, n)),
    });

    // what runs[..ri] add to the rank and take off the score when they hold
    // only their forced blanks and every leftover blank is chosen above them
    // the same with one leftover blank still to choose above them
    // a run's rank and drop when it is given the last leftover blank, the runs
    // below it holding only forced blanks, for the runs that can be given one
    // in order, and how many such runs lie below runs[ri]
    let mut real_from = 0usize;
    for (ri, &(letter, start, count, forced)) in runs[..num_runs].iter().enumerate().rev() {
        let real = count - forced;
        real_from += real;
        chain_rank[ri + 1] = steps.of(letter, real_from.saturating_sub(leftover), real);
        one_rank[ri + 1] = steps.of(
            letter,
            real_from.saturating_sub(leftover.saturating_sub(1)),
            real,
        );
        if real != 0 {
            last_rank[ri] = steps.of(letter, real_from.saturating_sub(leftover), real - 1);
        }
        chain_drop[ri + 1] = if forced == 0 {
            0
        } else {
            placed[start + forced - 1].1
        };
    }
    for ri in 0..num_runs {
        chain_rank[ri + 1] += chain_rank[ri];
        chain_drop[ri + 1] += chain_drop[ri];
        one_rank[ri + 1] += one_rank[ri];
    }
    let mut num_last = 0;
    for (ri, &(_, start, count, forced)) in runs[..num_runs].iter().enumerate() {
        num_below[ri] = num_last;
        if count != forced {
            last_rank[num_last] = last_rank[ri]
                .wrapping_add(chain_rank[ri])
                .wrapping_sub(one_rank[ri + 1]);
            last_drop[num_last] = placed[start + forced].1 - (chain_drop[ri + 1] - chain_drop[ri]);
            num_last += 1;
        }
    }
    num_below[num_runs] = num_last;

    // the runs taken from the last letter back
    struct Ctx<'a> {
        runs: &'a [Run],
        placed: &'a [(u8, i32)],
        steps: &'a RankSteps,
        size: usize,
        size_start: usize,
        sheet: &'a mut [i32],
        real_score: i32,
        leftover: usize,
        total_forced: usize,
        chain_rank: &'a [usize],
        chain_drop: &'a [i32],
        one_rank: &'a [usize],
        last_rank: &'a [usize],
        last_drop: &'a [i32],
        num_below: &'a [usize],
        last_key: usize,
        spent_key: usize,
    }
    impl Ctx<'_> {
        // the walk from runs[ri - 1] down, with leftover blanks still to
        // choose (at least one), the real tiles from runs[ri] on, what their
        // letters add to the rank, and what their blanks take off. A run given
        // no more blanks is passed in the loop
        fn walk(
            &mut self,
            mut ri: usize,
            leftover: usize,
            mut real_after: usize,
            mut rank: usize,
            mut drop_acc: i32,
        ) {
            while ri > 0 {
                let (letter, start, count, forced) = self.runs[ri - 1];
                for extra in 1..=(count - forced).min(leftover) {
                    let real = count - forced - extra;
                    let from_here = real_after + real;
                    let rank_here = rank + self.steps.of(letter, from_here, real);
                    let drop_here = drop_acc + self.placed[start + forced + extra - 1].1;
                    if extra == leftover {
                        self.spent(ri - 1, rank_here, drop_here);
                    } else if leftover - extra == 1 {
                        self.last(ri - 1, rank_here, drop_here);
                    } else {
                        self.walk(ri - 1, leftover - extra, from_here, rank_here, drop_here);
                    }
                }
                let real = count - forced;
                real_after += real;
                rank += self.steps.of(letter, real_after, real);
                drop_acc += self.chain_drop[ri] - self.chain_drop[ri - 1];
                ri -= 1;
            }
            let blanks = self.total_forced + self.leftover - leftover;
            let key = self.size_start + self.steps.of(0, self.size, blanks) + rank;
            let slot = &mut self.sheet[key];
            *slot = (*slot).max(self.real_score - drop_acc);
        }

        fn start(&mut self, num_runs: usize) {
            match self.leftover {
                0 => self.spent(num_runs, 0, 0),
                1 => self.last(num_runs, 0, 0),
                _ => self.walk(num_runs, self.leftover, 0, 0, 0),
            }
        }

        // the walk with one leftover blank still to choose: the runs below
        // runs[ri] take it or not, one cell each
        #[inline(always)]
        fn last(&mut self, ri: usize, rank: usize, drop_acc: i32) {
            let rank = rank + self.one_rank[ri];
            let value = self.real_score - drop_acc - self.chain_drop[ri];
            let slot = &mut self.sheet[self.last_key + rank];
            *slot = (*slot).max(value);
            let base = self.spent_key.wrapping_add(rank);
            for (&add, &sub) in self.last_rank[..self.num_below[ri]]
                .iter()
                .zip(&self.last_drop[..self.num_below[ri]])
            {
                let slot = &mut self.sheet[base.wrapping_add(add)];
                *slot = (*slot).max(value - sub);
            }
        }

        // every blank is chosen above runs[..ri], which hold only forced ones
        fn spent(&mut self, ri: usize, rank: usize, drop_acc: i32) {
            let key = self.spent_key + rank + self.chain_rank[ri];
            let slot = &mut self.sheet[key];
            *slot = (*slot).max(self.real_score - drop_acc - self.chain_drop[ri]);
        }
    }

    Ctx {
        runs: &runs[..num_runs],
        placed,
        steps,
        size: n,
        size_start,
        sheet,
        real_score: real_score.raw(),
        leftover,
        total_forced,
        chain_rank,
        chain_drop,
        one_rank,
        last_rank,
        last_drop,
        num_below,
        last_key: size_start + steps.of(0, n, total_forced + leftover.saturating_sub(1)),
        spent_key: size_start + steps.of(0, n, total_forced + leftover),
    }
    .start(num_runs);
    if let Some(at) = floor_at {
        taken[..num_runs].fill(0);
        let mut dearest = 0;
        for _ in 0..leftover.min(n) {
            let mut best = (i32::MIN, 0);
            for (ri, &(_, start, count, _)) in runs[..num_runs].iter().enumerate() {
                let left = count - taken[ri];
                if left != 0 {
                    let last = start + left - 1;
                    let delta = placed[last].1 - if left > 1 { placed[last - 1].1 } else { 0 };
                    best = best.max((delta, ri));
                }
            }
            dearest += best.0;
            taken[best.1] += 1;
        }
        let floor = real_score.raw() - dearest;
        floors[at].1 = floors[at].1.max(floor);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[inline]
    fn a_lattice_ranks_every_multiset_back_to_itself() {
        let lat = MultisetLattice::new(3, 2).unwrap();

        assert_eq!(lat.len(), 10);
        for idx in 0..lat.len() {
            let tally = lat.tally(idx).unwrap();
            assert_eq!(lat.rank(&tally).unwrap(), idx as u32);
            assert!(tally.iter().map(|&c| c as usize).sum::<usize>() <= 2);
        }
    }

    // sums told to pause so many times and then no more are those never told
    // to
    #[test]
    #[inline]
    fn sums_over_holders_go_on_wherever_they_paused() {
        let lat = MultisetLattice::new(12, 6).unwrap();
        let least = 2;
        let start = lat.size_start(least);
        let begun = (start..lat.len())
            .map(|i| (i * 7 % 101) as f64)
            .collect::<Vec<_>>();
        let mut whole = begun.clone();
        assert!(lat.sum_over_holders(least, &mut whole, (&mut (0, 0), None)));
        for pauses in 1.. {
            let (mut sums, mut at) = (begun.clone(), (0, 0));
            let mut paused = 0;
            while paused < pauses
                && !lat.sum_over_holders(least, &mut sums, (&mut at, Some(&|| true)))
            {
                paused += 1;
            }
            if paused < pauses {
                assert!(paused > 4, "{paused}");
                break;
            }
            assert!(lat.sum_over_holders(least, &mut sums, (&mut at, None)));
            assert_eq!(sums, whole, "{pauses}");
        }
    }

    #[test]
    #[inline]
    fn a_lattice_counts_one_to_sixty_four_letters() {
        assert!(check_letters(0).is_err());
        assert!(check_letters(1).is_ok());
        assert!(check_letters(64).is_ok());
        assert!(check_letters(65).is_err());
        assert!(MultisetLattice::new(1, 7).is_ok());
        assert!(MultisetLattice::new(64, 1).is_ok());
        assert!(MultisetLattice::new(64, 255).is_err());
        assert!(MultisetLattice::new(64, 8).is_err());
        assert!(MultisetLattice::new(1, usize::from(u8::MAX) + 1).is_err());
        let lat = MultisetLattice::new(3, 2).unwrap();
        assert!(lat.rank(&[0, 0, 0, 1]).is_err());
        assert!(lat.unrank_into(lat.len(), &mut [0; 3]).is_err());
    }

    #[test]
    #[inline]
    fn an_english_sized_lattice_ranks_back_at_every_sample() {
        let lat = MultisetLattice::new(27, 7).unwrap();
        assert_eq!(lat.len(), 5379616);
        let mut buf = vec![0u8; 27];
        for idx in (0..lat.len()).step_by(997) {
            lat.unrank_into(idx, &mut buf).unwrap();
            assert_eq!(lat.rank(&buf).unwrap(), idx as u32, "roundtrip idx {idx}");
        }
    }

    #[test]
    #[inline]
    fn naive_best_equity_matches_hand_calc() {
        let lat = MultisetLattice::new(2, 2).unwrap();

        let mut sheet = vec![0i32; lat.len()];
        sheet[lat.rank(&[1, 0]).unwrap() as usize] = 5000;
        sheet[lat.rank(&[0, 1]).unwrap() as usize] = 3000;
        let mut leave = vec![0i32; lat.len()];
        leave[lat.rank(&[1, 0]).unwrap() as usize] = 4000;
        leave[lat.rank(&[0, 1]).unwrap() as usize] = 1000;

        let (eq, kept) = naive_best_equity(&lat, &sheet, &leave, &[1, 1]);
        assert_eq!(eq, equity::Equity::new(7000));
        assert_eq!(kept, vec![0u8]);
    }

    #[test]
    #[inline]
    fn best_equity_of_matches_naive_at_every_size() {
        let lat = MultisetLattice::new(4, 4).unwrap();

        let mut sheet = vec![0i32; lat.len()];
        let mut leave = vec![0i32; lat.len()];
        for idx in 0..lat.len() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            if (h & 3) != 0 {
                sheet[idx] = h.rem_euclid(20000);
            }
            leave[idx] = h.rem_euclid(8000) - 4000;
        }
        let mut best = vec![UNPLAYABLE.raw(); lat.len()];
        best_equity_table(&lat, &sheet, &leave, &mut best);

        for (idx, &b) in best.iter().enumerate() {
            let tally = lat.tally(idx).unwrap();
            let (naive, _) = naive_best_equity(&lat, &sheet, &leave, &tally);
            let one = best_equity_of(&lat, &sheet, &leave, &tally);
            assert_eq!(one, naive, "mismatch at idx {idx} tally {tally:?}");
            if idx >= lat.full_rack_start() {
                assert_eq!(one.raw(), b, "table differs at idx {idx} tally {tally:?}");
            }
        }
        assert_eq!(
            best_equity_of(&lat, &sheet, &leave, &[2, 2, 1, 0]),
            UNPLAYABLE
        );
        assert_eq!(best_equity_of(&lat, &sheet, &leave, &[1, 1, 1]), UNPLAYABLE);
        assert_eq!(
            best_equity_of(&lat, &sheet[1..], &leave, &[1, 1, 1, 1]),
            UNPLAYABLE
        );
        assert_eq!(
            best_equity_of(&lat, &sheet, &leave[1..], &[1, 1, 1, 1]),
            UNPLAYABLE
        );
    }

    // every sub-multiset of left tiles of rack, in the order
    // each_tally_of_size walks them: the first letter's count rising slowest
    fn each_sub(rack: &[u8], t: usize, left: usize, cur: &mut [u8], f: &mut impl FnMut(&[u8])) {
        if t == rack.len() {
            if left == 0 {
                f(cur);
            }
            return;
        }
        for c in 0..=(rack[t] as usize).min(left) {
            cur[t] = c as u8;
            each_sub(rack, t + 1, left - c, cur, f);
        }
        cur[t] = 0;
    }

    #[test]
    #[inline]
    fn best_keep_of_is_the_first_best_leave_in_tally_order() {
        let lat = MultisetLattice::new(4, 4).unwrap();
        let mut leave = vec![0i32; lat.len()];
        for (idx, slot) in leave.iter_mut().enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            // few values, so that ties are common
            *slot = h.rem_euclid(5) - 2;
        }
        let mut checked = 0;
        for idx in 0..lat.len() {
            let tally = lat.tally(idx).unwrap();
            let size = tally.iter().map(|&c| c as usize).sum::<usize>();
            for keep in 0..=5 {
                let mut want = (UNPLAYABLE, !0u32);
                let mut cur = vec![0u8; 4];
                each_sub(&tally, 0, keep, &mut cur, &mut |kept| {
                    let kr = lat.rank(kept).unwrap();
                    let value = equity::Equity::new(leave[kr as usize]);
                    if value > want.0 {
                        want = (value, kr);
                    }
                });
                assert_eq!(
                    best_keep_of(&lat, &leave, &tally, keep).unwrap(),
                    want,
                    "tally {tally:?} keep {keep}"
                );
                checked += usize::from(keep <= size);
            }
        }
        assert!(checked > 0);
        assert_eq!(
            best_keep_of(&lat, &leave, &[1, 1, 1], 1).unwrap(),
            (UNPLAYABLE, !0)
        );
        assert_eq!(
            best_keep_of(&lat, &leave[1..], &[1, 1, 1, 1], 1).unwrap(),
            (UNPLAYABLE, !0)
        );
    }

    #[test]
    #[inline]
    fn the_walks_fit_a_small_stack() {
        // the walks recurse a frame a letter, over an alphabet the size of
        // English's, so they run on a thread with far less stack than a main
        // thread has
        let lat = MultisetLattice::new(27, 3).unwrap();
        let mut unseen = vec![0u8; 27];
        for (t, slot) in unseen.iter_mut().enumerate() {
            *slot = (t % 4) as u8;
        }
        let mut sheet = vec![0i32; lat.len()];
        let mut leave = vec![0i32; lat.len()];
        for idx in 0..lat.len() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            sheet[idx] = h.rem_euclid(20000);
            leave[idx] = h.rem_euclid(8000) - 4000;
        }
        let (full, value) = std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(256 << 10)
                .spawn_scoped(s, || {
                    let mut best = vec![UNPLAYABLE.raw(); lat.len()];
                    best_equity_table(&lat, &sheet, &leave, &mut best);
                    let mut num = vec![0i64; lat.len()];
                    let mut den = vec![0u64; lat.len()];
                    apportion_table(&lat, &best, &unseen, &mut num, &mut den).unwrap();
                    let tally = vec![0u8; 27];
                    let value = leave_value_by_draw(&lat, &best, &unseen, &tally).unwrap();
                    let mut placed = vec![(1u8, 5i32), (2, 7), (3, 9)];
                    record_blank_variants::<true>(
                        &lat,
                        &mut sheet,
                        equity::Equity::new(40000),
                        &mut placed,
                        &unseen,
                        1,
                        &mut BlankScratch::new(&mut vec![(0, i32::MIN); lat.len()]),
                    )
                    .unwrap();
                    (best[lat.full_rack_start()], value)
                })
                .unwrap()
                .join()
                .unwrap()
        });
        assert_ne!(full, UNPLAYABLE.raw());
        assert_ne!(value, UNPLAYABLE);
    }

    #[test]
    #[inline]
    fn dynamic_leave_matches_draw_with_s_added() {
        let lat = MultisetLattice::new(3, 3).unwrap();
        let add = AddTable::new(&lat, false).unwrap();
        let pool = [3u8, 2u8, 2u8];
        let mut full_v = vec![UNPLAYABLE.raw(); lat.len()];
        for (idx, slot) in full_v.iter_mut().enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            *slot = h.rem_euclid(20000) - 5000;
        }
        for s_idx in 0..lat.len() {
            let s = lat.tally(s_idx).unwrap();
            let s_size: usize = s.iter().map(|&c| c as usize).sum();
            let draw = lat.rack_size() - s_size;
            let mut unseen = [0u8; 3];
            for t in 0..3 {
                unseen[t] = pool[t] + s[t];
            }
            let dyn_v = dynamic_leave_value(&lat, &add, &full_v, &pool, s_idx, draw);
            let ref_v = leave_value_by_draw(&lat, &full_v, &unseen, &s).unwrap();
            assert_eq!(dyn_v, ref_v, "S={s:?} (idx {s_idx})");
        }
    }

    #[test]
    #[inline]
    fn apportion_table_matches_naive() {
        assert!(n_choose_k(u64::from(u8::MAX), 12).is_err());
        assert!(i64::MAX.mean(1).is_err());
        assert!(1i64.divided_exactly(0).is_err());
        let lat = MultisetLattice::new(3, 3).unwrap();
        let unseen = [4u8, 3u8, 2u8];
        let mut best = vec![UNPLAYABLE.raw(); lat.len()];
        for (idx, slot) in best.iter_mut().enumerate().skip(lat.full_rack_start()) {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            *slot = h.rem_euclid(20000) - 5000;
        }
        let mut num = vec![0i64; lat.len()];
        let mut den = vec![0u64; lat.len()];
        apportion_table(&lat, &best, &unseen, &mut num, &mut den).unwrap();

        let n = lat.num_letters();
        let mut num_naive = vec![0f64; lat.len()];
        let mut den_naive = vec![0f64; lat.len()];
        for (ridx, &bval) in best.iter().enumerate().skip(lat.full_rack_start()) {
            let rk = lat.tally(ridx).unwrap();
            let mut w = 1.0f64;
            for t in 0..n {
                w *= n_choose_k(u64::from(unseen[t]), u64::from(rk[t])).unwrap() as f64;
            }
            if w == 0.0 {
                continue;
            }
            let e = f64::from(bval);
            let mut s = vec![0u8; n];

            for a in 0..=rk[0] {
                for b in 0..=rk[1] {
                    for c in 0..=rk[2] {
                        s[0] = a;
                        s[1] = b;
                        s[2] = c;
                        let sr = lat.rank(&s).unwrap() as usize;
                        num_naive[sr] += w * e;
                        den_naive[sr] += w;
                    }
                }
            }
        }
        for idx in 0..lat.len() {
            assert!(
                (num[idx] as f64 - num_naive[idx]).abs() <= 1e-6 * num_naive[idx].abs().max(1.0),
                "num mismatch at {idx}: {} vs {}",
                num[idx],
                num_naive[idx]
            );
            assert!(
                (den[idx] as f64 - den_naive[idx]).abs() <= 1e-6 * den_naive[idx].abs().max(1.0),
                "den mismatch at {idx}: {} vs {}",
                den[idx],
                den_naive[idx]
            );
        }
    }

    #[test]
    #[inline]
    fn apportion_fused_matches_split() {
        // each way apportion_fused can go against apportion_table. The add
        // table is by index alone or by letter too. The pool holds every
        // letter or lacks one (whose superset pass is then skipped), and may
        // hold a full rack of the last letter (each size's first multiset).
        // Plays score up to 20,000 or 1,000 against leaves of -4,000 to 4,000,
        // so a rack's best is a play, or often an exchange
        let lat = MultisetLattice::new(4, 4).unwrap();
        for top in [20000, 1000] {
            let mut sheet = vec![0i32; lat.len()]; // >= 0, like a built sheet
            let mut leave = vec![0i32; lat.len()];
            for idx in 0..lat.len() {
                let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
                if (h & 3) != 0 {
                    sheet[idx] = h.rem_euclid(top);
                }
                leave[idx] = h.rem_euclid(8000) - 4000;
            }
            let mut best = vec![UNPLAYABLE.raw(); lat.len()];
            best_equity_table(&lat, &sheet, &leave, &mut best);
            let tables = [
                AddTable::new(&lat, false).unwrap(),
                AddTable::new_with_threads(&lat, 3, true).unwrap(),
            ];
            let mut leave_max = vec![0i32; lat.len()];
            subset_max_transform(&lat, &tables[0], &leave, &mut leave_max);
            let mut maxsheet = vec![0i32; lat.len()];

            for unseen in [[3u8, 2, 4, 1], [3, 0, 4, 1], [2, 1, 0, 4]] {
                let mut num_a = vec![0i64; lat.len()];
                let mut den_a = vec![0u64; lat.len()];
                apportion_table(&lat, &best, &unseen, &mut num_a, &mut den_a).unwrap();
                for (by_letter, add) in tables.iter().enumerate() {
                    for scatter in [false, true] {
                        for zeta in [false, true] {
                            let lo = lat.full_rack_start();
                            let mut num_b = vec![0i64; lo];
                            let mut den_b = vec![0u64; lo];
                            let mut ways_b = vec![0u64; lat.len() - lo];
                            // what a board before leaves there, never read
                            // back
                            maxsheet.fill(UNPLAYABLE.raw());
                            assert!(
                                apportion_fused(
                                    &lat,
                                    add,
                                    &ApportionBoard {
                                        sheet: &sheet,
                                        leave: &leave,
                                        leave_max: &leave_max,
                                        unseen: &unseen,
                                    },
                                    ApportionOut {
                                        num: &mut num_b,
                                        den: &mut den_b,
                                        ways: &mut ways_b,
                                    },
                                    &mut maxsheet,
                                    ApportionMode {
                                        zeta,
                                        null_leave: false,
                                        scatter,
                                    },
                                )
                                .unwrap()
                            );
                            let case = (top, unseen, by_letter, zeta, scatter);
                            for idx in 0..lo {
                                assert_eq!(num_a[idx], num_b[idx], "num at {idx} {case:?}");
                                assert_eq!(den_a[idx], den_b[idx], "den at {idx} {case:?}");
                            }
                            // a full rack: its deals, and its best for each
                            for (idx, &ways) in (lo..).zip(&ways_b) {
                                assert_eq!(den_a[idx], ways, "ways at {idx} {case:?}");
                                let num = if ways == 0 {
                                    0
                                } else {
                                    ways as i64 * i64::from(maxsheet[idx])
                                };
                                assert_eq!(num_a[idx], num, "best at {idx} {case:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[inline]
    fn apportion_completions_matches_drawing_the_missing_tiles() {
        let lat = MultisetLattice::new(3, 3).unwrap();
        let add = AddTable::new_with_threads(&lat, 1, false).unwrap();
        let full_start = lat.full_rack_start();
        let leave = vec![0; lat.len()];
        let mut sheet = vec![UNPLAYABLE.raw(); lat.len()];
        for (idx, score) in sheet.iter_mut().enumerate().skip(full_start) {
            *score = (idx as i32 * 101) - 1100;
        }
        let tallies: Vec<_> = (0..lat.len()).map(|idx| lat.tally(idx).unwrap()).collect();

        for pool in [[4, 3, 2], [1, 2, 0], [0, 1, 1]] {
            for zeta in [false, true] {
                let mut num = vec![0i64; full_start];
                let mut den = vec![0u64; full_start];
                let mut drawn = vec![0u64; drawn_len(&lat)];
                let mut best = vec![UNPLAYABLE.raw(); lat.len()];
                assert!(
                    apportion_fused_completions(
                        &lat,
                        &add,
                        &ApportionBoard {
                            sheet: &sheet,
                            leave: &leave,
                            leave_max: &leave,
                            unseen: &pool,
                        },
                        CompletionsOut {
                            num: &mut num,
                            den: &mut den,
                            drawn: &mut drawn,
                        },
                        &mut best,
                        ApportionMode {
                            zeta,
                            null_leave: false,
                            scatter: false,
                        },
                    )
                    .unwrap()
                );
                for (idx, kept) in tallies.iter().enumerate().take(full_start) {
                    let mut sum = 0.0;
                    let mut weight = 0;
                    for (ridx, rack) in tallies.iter().enumerate().skip(full_start) {
                        if (0..pool.len()).any(|t| kept[t] > rack[t] || rack[t] > pool[t]) {
                            continue;
                        }
                        let ways: u64 = (0..pool.len())
                            .map(|t| {
                                n_choose_k(
                                    u64::from(pool[t] - kept[t]),
                                    u64::from(rack[t] - kept[t]),
                                )
                                .unwrap()
                            })
                            .product();
                        sum += ways as f64 * f64::from(sheet[ridx]);
                        weight += ways;
                    }
                    if weight == 0 {
                        assert_eq!(den[idx], 0, "{pool:?} {kept:?} zeta={zeta}");
                    } else {
                        assert!(den[idx] > 0, "{pool:?} {kept:?} zeta={zeta}");
                        assert!(
                            (num[idx] as f64 / den[idx] as f64 - sum / weight as f64).abs() < 1e-9,
                            "{pool:?} {kept:?} zeta={zeta}",
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[inline]
    fn apportion_fused_null_leave_matches() {
        // as apportion_fused_matches_split, with every leave worth nothing
        let lat = MultisetLattice::new(4, 4).unwrap();
        let mut sheet = vec![0i32; lat.len()]; // >= 0, like a built sheet
        let leave = vec![0i32; lat.len()]; // null klv -> all zero
        for (idx, slot) in sheet.iter_mut().enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            if (h & 3) != 0 {
                *slot = h.rem_euclid(20000);
            }
        }
        let mut best = vec![UNPLAYABLE.raw(); lat.len()];
        best_equity_table(&lat, &sheet, &leave, &mut best);
        let tables = [
            AddTable::new(&lat, false).unwrap(),
            AddTable::new_with_threads(&lat, 3, true).unwrap(),
        ];
        let mut leave_max = vec![0i32; lat.len()];
        subset_max_transform(&lat, &tables[0], &leave, &mut leave_max);
        let mut maxsheet = vec![0i32; lat.len()];

        for unseen in [[3u8, 2, 4, 1], [3, 0, 4, 1], [2, 1, 0, 4]] {
            let mut num_a = vec![0i64; lat.len()];
            let mut den_a = vec![0u64; lat.len()];
            apportion_table(&lat, &best, &unseen, &mut num_a, &mut den_a).unwrap();
            for (by_letter, add) in tables.iter().enumerate() {
                for null_leave in [false, true] {
                    for zeta in [false, true] {
                        let lo = lat.full_rack_start();
                        let mut num_b = vec![0i64; lo];
                        let mut den_b = vec![0u64; lo];
                        let mut ways_b = vec![0u64; lat.len() - lo];
                        // what a board before leaves there, never read back
                        maxsheet.fill(UNPLAYABLE.raw());
                        assert!(
                            apportion_fused(
                                &lat,
                                add,
                                &ApportionBoard {
                                    sheet: &sheet,
                                    leave: &leave,
                                    leave_max: &leave_max,
                                    unseen: &unseen,
                                },
                                ApportionOut {
                                    num: &mut num_b,
                                    den: &mut den_b,
                                    ways: &mut ways_b,
                                },
                                &mut maxsheet,
                                ApportionMode {
                                    zeta,
                                    null_leave,
                                    scatter: false,
                                },
                            )
                            .unwrap()
                        );
                        let case = (unseen, by_letter, zeta, null_leave);
                        for idx in 0..lo {
                            assert_eq!(num_a[idx], num_b[idx], "num at {idx} {case:?}");
                            assert_eq!(den_a[idx], den_b[idx], "den at {idx} {case:?}");
                        }
                        // a full rack: its deals, and its best for each
                        for (idx, &ways) in (lo..).zip(&ways_b) {
                            assert_eq!(den_a[idx], ways, "ways at {idx} {case:?}");
                            let num = if ways == 0 {
                                0
                            } else {
                                ways as i64 * i64::from(maxsheet[idx])
                            };
                            assert_eq!(num_a[idx], num, "best at {idx} {case:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[inline]
    fn apportion_fused_sums_past_i64_in_i128() {
        // a pool of 765 tiles and racks of 4: C(765, 4) draw ways times bests
        // near i32::MAX pass 2^63, so an i64 table takes no sums and an i128
        // one takes what apportion_table makes
        let lat = MultisetLattice::new(3, 4).unwrap();
        let unseen = [255u8, 255, 255];
        let mut sheet = vec![0i32; lat.len()];
        for (idx, slot) in sheet.iter_mut().enumerate().skip(1) {
            *slot = i32::MAX - idx as i32;
        }
        let leave = vec![0i32; lat.len()];
        let mut best = vec![UNPLAYABLE.raw(); lat.len()];
        best_equity_table(&lat, &sheet, &leave, &mut best);
        let mut num_a = vec![0i128; lat.len()];
        let mut den_a = vec![0u64; lat.len()];
        apportion_table(&lat, &best, &unseen, &mut num_a, &mut den_a).unwrap();
        let add = AddTable::new(&lat, false).unwrap();
        let lo = lat.full_rack_start();
        let mut maxsheet = vec![0i32; lat.len()];
        let board = ApportionBoard {
            sheet: &sheet,
            leave: &leave,
            leave_max: &leave,
            unseen: &unseen,
        };
        for zeta in [false, true] {
            let mode = || ApportionMode {
                zeta,
                null_leave: false,
                scatter: false,
            };
            let mut den = vec![0u64; lo];
            let mut ways = vec![0u64; lat.len() - lo];
            let mut narrow = vec![0i64; lo];
            assert!(
                !apportion_fused(
                    &lat,
                    &add,
                    &board,
                    ApportionOut {
                        num: &mut narrow,
                        den: &mut den,
                        ways: &mut ways,
                    },
                    &mut maxsheet,
                    mode(),
                )
                .unwrap()
            );
            assert!(narrow.iter().all(|&v| v == 0) && den.iter().all(|&v| v == 0));
            let mut wide = vec![0i128; lo];
            ways.fill(0);
            assert!(
                apportion_fused(
                    &lat,
                    &add,
                    &board,
                    ApportionOut {
                        num: &mut wide,
                        den: &mut den,
                        ways: &mut ways,
                    },
                    &mut maxsheet,
                    mode(),
                )
                .unwrap()
            );
            assert_eq!(wide[..], num_a[..lo], "zeta={zeta}");
            assert_eq!(den[..], den_a[..lo], "zeta={zeta}");
        }
    }

    // record_blank_variants as plainly as it can be put: each count of blanks
    // a letter's placed tiles can take, its cheapest tiles blanked first, the
    // whole tally ranked
    fn record_blank_variants_by_rank(
        lat: &MultisetLattice,
        sheet: &mut [i32],
        real_score: equity::Equity,
        placed: &[(u8, i32)],
        unseen: &[u8],
        num_blanks_eff: usize,
    ) {
        let rack_size = lat.rack_size();
        if placed.is_empty() || placed.len() > rack_size {
            return;
        }
        let mut sorted = placed.to_vec();
        sorted.sort_unstable();
        let runs = sorted
            .chunk_by(|a, b| a.0 == b.0)
            .map(|run| {
                let real = (unseen[run[0].0 as usize] as usize).min(rack_size);
                (run[0].0, run.len().saturating_sub(real), run)
            })
            .collect::<Vec<_>>();
        let mut blanks = vec![0usize; runs.len()];
        loop {
            if (0..runs.len()).all(|i| blanks[i] >= runs[i].1)
                && blanks.iter().sum::<usize>() <= num_blanks_eff
            {
                let mut tally = vec![0u8; lat.num_letters()];
                tally[0] = blanks.iter().sum::<usize>() as u8;
                let mut val = real_score.raw();
                for (i, &(letter, _, run)) in runs.iter().enumerate() {
                    tally[letter as usize] = (run.len() - blanks[i]) as u8;
                    val -= run[..blanks[i]].iter().map(|e| e.1).sum::<i32>();
                }
                let slot = &mut sheet[lat.rank(&tally).unwrap() as usize];
                *slot = (*slot).max(val);
            }
            // the next count of blanks, as an odometer over the runs
            let mut i = 0;
            while i < runs.len() && blanks[i] == runs[i].2.len() {
                blanks[i] = 0;
                i += 1;
            }
            if i == runs.len() {
                return;
            }
            blanks[i] += 1;
        }
    }

    #[test]
    #[inline]
    fn record_blank_variants_matches_ranking_each_tally() {
        use rand::prelude::*;
        let lat = MultisetLattice::new(6, 7).unwrap();
        let mut fast = vec![0i32; lat.len()];
        let mut plain = vec![0i32; lat.len()];
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        for _ in 0..3000 {
            let unseen = (0..6).map(|_| rng.random_range(0..5u8)).collect::<Vec<_>>();
            let num_blanks_eff = rng.random_range(0..4usize);
            let real_score = equity::Equity::new(rng.random_range(0..200i32));
            let mut placed = (0..rng.random_range(1..=7usize))
                .map(|_| (rng.random_range(1..=5u8), rng.random_range(0..30i32)))
                .collect::<Vec<_>>();
            record_blank_variants_by_rank(
                &lat,
                &mut plain,
                real_score,
                &placed,
                &unseen,
                num_blanks_eff,
            );
            record_blank_variants::<true>(
                &lat,
                &mut fast,
                real_score,
                &mut placed,
                &unseen,
                num_blanks_eff,
                &mut BlankScratch::new(&mut vec![(0, i32::MIN); lat.len()]),
            )
            .unwrap();
        }
        let valued = plain.iter().filter(|&&v| v != 0).count();
        assert!(valued > lat.len() / 2, "{valued} of {}", lat.len());
        assert_eq!(fast, plain);
    }

    #[test]
    #[inline]
    fn record_blank_variants_enumerates_designations() {
        let lat = MultisetLattice::new(4, 4).unwrap();
        let key = |tally: &[u8]| lat.rank(tally).unwrap() as usize;
        let run = |placed: &mut [(u8, i32)], unseen: &[u8], blanks: usize, real_score: i32| {
            let mut sheet = vec![0i32; lat.len()];
            let real_score = equity::Equity::new(real_score);
            record_blank_variants::<true>(
                &lat,
                &mut sheet,
                real_score,
                placed,
                unseen,
                blanks,
                &mut BlankScratch::new(&mut vec![(0, i32::MIN); lat.len()]),
            )
            .unwrap();
            sheet
        };

        let sheet = run(&mut [(1, 10), (1, 4)], &[0, 2, 0, 0], 1, 100);
        assert_eq!(sheet[key(&[0, 2, 0, 0])], 100); // {A,A}
        assert_eq!(sheet[key(&[1, 1, 0, 0])], 96); // {blank,A}, dropped 4
        // {blank,blank}: only 1 blank, unreached
        assert_eq!(sheet[key(&[2, 0, 0, 0])], 0);

        let sheet = run(&mut [(1, 10), (1, 4)], &[0, 1, 0, 0], 2, 100);
        assert_eq!(sheet[key(&[0, 2, 0, 0])], 0); // {A,A} infeasible
        // {blank,A}: drop the cheaper (4)
        assert_eq!(sheet[key(&[1, 1, 0, 0])], 96);
        // {blank,blank}: drop both (4+10)
        assert_eq!(sheet[key(&[2, 0, 0, 0])], 86);

        let sheet = run(&mut [(1, 8), (2, 5), (3, 3)], &[0, 0, 0, 0], 2, 70);
        assert!(sheet.iter().all(|&v| v == 0));

        let sheet = run(&mut [(1, 8), (2, 6)], &[0, 1, 1, 0], 1, 50);
        assert_eq!(sheet[key(&[0, 1, 1, 0])], 50); // {A,B} all real
        // {blank,B}: A is the blank, drop 8
        assert_eq!(sheet[key(&[1, 0, 1, 0])], 42);
        // {blank,A}: B is the blank, drop 6
        assert_eq!(sheet[key(&[1, 1, 0, 0])], 44);
        // two blanks unreached (1 blank)
        assert_eq!(sheet[key(&[2, 0, 0, 0])], 0);

        let mut sheet = vec![0i32; lat.len()];
        let mut floors = vec![(0, i32::MIN); lat.len()];
        let mut scratch = BlankScratch::new(&mut floors);
        record_blank_variants::<true>(
            &lat,
            &mut sheet,
            equity::Equity::new(100),
            &mut [(1, 10), (1, 4)],
            &[0, 2, 0, 0],
            1,
            &mut scratch,
        )
        .unwrap();
        record_blank_variants::<true>(
            &lat,
            &mut sheet,
            equity::Equity::new(120),
            &mut [(1, 10), (1, 4)],
            &[0, 2, 0, 0],
            1,
            &mut scratch,
        )
        .unwrap();
        // {A,A} from the better word
        assert_eq!(sheet[key(&[0, 2, 0, 0])], 120);
        assert_eq!(sheet[key(&[1, 1, 0, 0])], 116); // {blank,A} likewise
    }

    #[test]
    fn a_lattice_too_large_to_count_or_hold_is_refused() {
        let max_rack_size = usize::from(u8::MAX);
        let pascal = crate::prob::Pascal::with_rows(MAX_LETTERS + max_rack_size + 1);
        let rack_size = (1..=max_rack_size)
            .find(|&size| {
                let count = pascal.binom(MAX_LETTERS + size, size);
                u32::try_from(count).is_err() || usize::try_from(count).is_err()
            })
            .unwrap();
        let lat = MultisetLattice::new(MAX_LETTERS, rack_size - 1).unwrap();
        assert!(MultisetLattice::new(MAX_LETTERS, rack_size).is_err());
        if lat.len() > isize::MAX as usize / std::mem::size_of::<u64>() {
            assert!(lat.dense(0u64).is_err());
        }
        assert!(MultisetLattice::new(MAX_LETTERS, rack_size + MAX_LETTERS).is_err());
        let small = MultisetLattice::new(27, 7).unwrap();
        assert_eq!(small.dense(0i32).unwrap().len(), small.len());
    }
}
