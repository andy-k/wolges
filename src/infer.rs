// Copyright (C) 2020-2026 Andy Kurnia.

// inferring the rack behind a move: every rack the unseen tiles could have
// dealt the mover, weighted by its chance of being dealt and by how far the
// move falls short of that rack's best play, valued the way the census sheet
// values a board

use super::{
    bites, census, endgame, equity, error, game_config, klv, kwg, movegen, parallelism,
    play_scorer, simmer,
};
use play_scorer::Scores as _;

// how far, in points of equity, a sim takes the opponent's last move to fall
// short of their best when it weighs the racks that could have made it
pub const FUZZ: f64 = 3.105;

#[inline]
pub fn bag_size(board_tiles: &[u8], game_config: &game_config::GameConfig) -> i64 {
    let on_board = board_tiles.iter().filter(|&&t| t != 0).count() as i64;
    i64::from(game_config.alphabet().num_tiles())
        - (on_board + i64::from(game_config.num_players()) * i64::from(game_config.rack_size()))
}

// with an empty bag, what keeping these tiles is worth, as the generator
// values it; all of a rack is kept by a pass
#[inline]
fn kept_with_no_bag<S: play_scorer::Scores>(
    game_config: &game_config::GameConfig,
    kept: &[u8],
    passed: bool,
) -> i32 {
    let points = (0u8..)
        .zip(kept)
        .map(|(tile, &count)| i32::from(count) * i32::from(game_config.alphabet().score(tile)))
        .sum::<i32>();
    let lost = match passed {
        true => S::pass_penalty(points),
        false => S::kept_penalty(points),
    };
    -lost * equity::SCALE
}

pub struct SpellTables<'a, N: kwg::Node, L: kwg::Node> {
    pub game_config: &'a game_config::GameConfig,
    pub graphs: &'a movegen::Vocab<N>,
    pub klv: &'a klv::Klv<L>,
    pub lat: &'a census::MultisetLattice,
}

pub struct SpellPool<'a> {
    pub unseen_tally: &'a [u8],
    pub num_blanks_eff: usize,
    pub rack_size: usize,
    pub phase: BoardPhase,
}

#[derive(Clone, PartialEq)]
pub enum BoardPhase {
    Opening,
    Midgame,
    Endgame,
}

impl BoardPhase {
    #[inline(always)]
    pub fn of_board(board_tiles: &[u8], game_config: &game_config::GameConfig) -> Self {
        if board_tiles.iter().all(|&t| t == 0) {
            return BoardPhase::Opening;
        }
        if bag_size(board_tiles, game_config) <= 0 {
            BoardPhase::Endgame
        } else {
            BoardPhase::Midgame
        }
    }

    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            BoardPhase::Opening => "opening",
            BoardPhase::Midgame => "midgame",
            BoardPhase::Endgame => "endgame",
        }
    }
}

#[inline]
pub fn opening_adjustment(
    phase: BoardPhase,
    game_config: &game_config::GameConfig,
    down: bool,
    idx: i8,
    word: &[u8],
) -> error::Returns<i32> {
    opening_adjustment_of::<play_scorer::PlayScorer>(phase, game_config, down, idx, word)
}

// the same, of a game whose placed tiles S reads
#[inline]
pub fn opening_adjustment_of<S: play_scorer::Scores>(
    phase: BoardPhase,
    game_config: &game_config::GameConfig,
    down: bool,
    idx: i8,
    word: &[u8],
) -> error::Returns<i32> {
    if phase != BoardPhase::Opening {
        return Ok(0);
    }
    let alphabet = game_config.alphabet();
    let hotspots = game_config.board_layout().danger_stars(down);
    let from = usize::try_from(idx)?;
    // a blank by what it stands for
    let is_vowel = |tile: u8| match tile & 0x80 {
        0 => alphabet.is_vowel(S::held_tile(tile)),
        _ => alphabet.is_vowel(tile),
    };
    let danger = hotspots
        .get(from..)
        .and_then(|tail| tail.get(..word.len()))
        .ok_or("opening play extends outside the board")?;
    Ok(-(equity::OPENING_HOTSPOT_PENALTY
        * word
            .iter()
            .zip(danger)
            .filter(|&(&tile, &danger)| danger && tile != 0 && is_vowel(tile))
            .count() as i32))
}

// how far a sheet that is filled in parts is
#[derive(Default)]
pub struct SheetPart {
    made: bool,  // the sheet's room begun
    begun: bool, // the walk
    ended: bool,
    lane: usize, // rows, then columns; or the whole board
    lanes: usize,
    from: u64,  // of the lane's multisets
    share: f64, // of the lane walked
    lists: Option<movegen::PoolLists>,
    part: movegen::PoolPart,
}

impl SheetPart {
    pub fn end(&mut self) {
        self.ended = true;
    }

    // the share of the lanes gone through, each alike
    fn walked(&self) -> f64 {
        match (self.ended, self.lanes) {
            (true, _) => 1.0,
            (_, 0) => 0.0,
            (_, lanes) => (self.lane as f64 + self.share) / lanes as f64,
        }
    }

    // the lane it is at, as a walk's rows and columns
    fn lane_bits(&self, rows: usize) -> (u128, u128) {
        match self.lane.checked_sub(rows) {
            None => (1 << self.lane, 0),
            Some(col) => (0, 1 << col),
        }
    }

    // on to the next lane
    fn next(&mut self) {
        self.lane += 1;
        self.from = 0;
        self.share = 0.0;
    }
}

// the nodes, or the blank choices, a sheet's walk takes before it asks whether
// to pause
const NODES_PAUSE_AFTER: u64 = if cfg!(test) { 1 << 4 } else { 1 << 13 };
const BLANKS_PAUSE_AFTER: u64 = if cfg!(test) { 1 << 4 } else { 1 << 10 };

// a list to this length, each new entry this: false, told to pause before it
// has them all
#[inline(always)]
fn grow<T: Copy>(
    list: &mut Vec<T>,
    to: usize,
    with: T,
    pause: Option<Pause<'_>>,
) -> error::Returns<bool> {
    match pause {
        Some(pause) => grow_in_steps(list, to, with, pause),
        None => {
            list.try_reserve(to.saturating_sub(list.len()))?;
            list.resize(to, with);
            Ok(true)
        }
    }
}

fn grow_in_steps<T: Copy>(
    list: &mut Vec<T>,
    to: usize,
    with: T,
    pause: Pause<'_>,
) -> error::Returns<bool> {
    const PAUSE_AFTER: usize = if cfg!(test) { 1 << 16 } else { 1 << 20 };
    list.try_reserve_exact(to.saturating_sub(list.len()))?;
    while list.len() < to {
        list.resize(to.min(list.len() + PAUSE_AFTER), with);
        if pause() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
pub fn build_sheet_spell_once<
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    move_generator: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    board_tiles: &[u8],
    tables: SpellTables<'_, N, L>,
    pool: SpellPool<'_>,
    (movegen_rack, blank_deltas): (&mut Vec<u8>, &mut Vec<(u8, i32)>),
    (sheet, part): (&mut [i32], Option<(&mut SheetPart, Pause<'_>)>),
) -> error::Returns<u64> {
    let SpellTables {
        game_config,
        graphs,
        klv,
        lat,
    } = tables;
    let SpellPool {
        unseen_tally,
        num_blanks_eff,
        rack_size,
        phase,
    } = pool;
    census::check_letters(unseen_tally.len())?;
    let num_letters = u8::try_from(unseen_tally.len())?;
    if usize::from(num_letters) != lat.num_letters() || num_letters != game_config.alphabet().len()
    {
        crate::return_error!("inference pool does not match the alphabet and lattice".to_string());
    }
    let mut n_cand = 0u64;
    let mut failure = None;
    let opening = phase == BoardPhase::Opening;
    let vocab_view = graphs.with_tables(None);
    let board_snapshot = &movegen::BoardSnapshot::new(board_tiles, game_config, &vocab_view, klv);
    let layout = game_config.board_layout();
    let dim = layout.dim();
    let (rows, cols) = (dim.rows as usize, dim.cols as usize);
    // jumbled, a multiset's arrangements on a span differ only in score and in
    // the opening's adjustment, which the walk weighs too, so each span offers
    // each multiset (and blank designation) once, at its best
    let jumbled = match game_config.game_rules() {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
    };
    if jumbled {
        movegen_rack.clear();
        for (t, &c) in (0..num_letters).zip(unseen_tally) {
            for _ in 0..c {
                movegen_rack.push(t);
            }
        }
        let mut tally = [0u8; census::MAX_LETTERS];
        let tally = &mut tally[..unseen_tally.len()];
        let mut found = |down, _, idx, word: &[u8], score: i32| {
            if failure.is_some() {
                return;
            }
            let adjustment = if opening {
                match opening_adjustment(phase.clone(), game_config, down, idx, word) {
                    Ok(value) => value,
                    Err(error) => {
                        failure = Some(error);
                        return;
                    }
                }
            } else {
                0
            };
            n_cand += 1;
            let score = score + adjustment;
            let mut present = 0u64;
            let mut size = 0;
            for &tile in word {
                if tile != 0 {
                    let letter = if tile & 0x80 != 0 { 0 } else { tile };
                    tally[usize::from(letter)] += 1;
                    present |= 1 << letter;
                    size += 1;
                }
            }
            let slot = &mut sheet[lat.rank_present_in_lattice(present, tally, size) as usize];
            *slot = (*slot).max(score);
        };
        let Some((part, pause)) = part else {
            move_generator.pool_plays_best_window(
                board_snapshot,
                movegen_rack,
                (u128::MAX, u128::MAX),
                0..u64::MAX,
                &mut movegen::PoolLists::default(),
                found,
            );
            return failure.map_or(Ok(n_cand), Err);
        };
        let star = (1 << layout.star_row(), 1 << layout.star_col());
        part.begun = true;
        part.lanes = if opening { 1 } else { rows + cols };
        while part.lane < part.lanes {
            let lanes = if opening { star } else { part.lane_bits(rows) };
            let to = part.from.saturating_add(BLANKS_PAUSE_AFTER);
            let seen = move_generator.pool_plays_best_part(
                board_snapshot,
                movegen_rack,
                movegen::PoolWindow {
                    lanes,
                    window: part.from..to,
                },
                BLANKS_PAUSE_AFTER,
                (part.lists.get_or_insert_default(), &mut part.part),
                &mut found,
            );
            match part.part.stopped_at().or((seen > to).then_some(to)) {
                Some(at) => {
                    part.from = at;
                    part.share = at as f64 / seen as f64;
                }
                None => {
                    part.next();
                    if let Some(lists) = &mut part.lists {
                        lists.clear();
                    }
                }
            }
            if pause() {
                return failure.map_or(Ok(n_cand), Err);
            }
        }
        part.end();
        return failure.map_or(Ok(n_cand), Err);
    }
    movegen_rack.clear();
    for (t, &c) in (0..num_letters).zip(unseen_tally) {
        for _ in 0..(c as usize).min(rack_size) {
            movegen_rack.push(t);
        }
    }
    let params = movegen::GenMovesParams {
        board_snapshot,
        rack: &movegen_rack[..],
        max_gen: 1,
        num_exchanges_by_this_player: i16::MAX,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    };
    let num_placed = rows.max(cols);
    // only Woadwage's walk scores a play as the recount does, and only its
    // plays are many enough to keep floors for
    let walk_scores = matches!(game_config.game_rules(), game_config::GameRules::Woadwage);
    let num_floors = if walk_scores { lat.len() } else { 0 };
    // the floors are kept from one part to the next
    if !part.as_ref().is_some_and(|(part, _)| part.begun) {
        play_scorer::fill_cross_words(board_snapshot, blank_deltas);
        blank_deltas.resize(blank_deltas.len() + num_placed + num_floors, (0, i32::MIN));
    }
    let num_crossed = blank_deltas.len() - num_placed - num_floors;
    let (cross, rest) = blank_deltas.split_at_mut(num_crossed);
    let (placed, floors) = rest.split_at_mut(num_placed);
    let mut variants = census::BlankScratch::new(floors);
    let mut tally = [0u8; census::MAX_LETTERS];
    let tally = &mut tally[..unseen_tally.len()];
    let mut found = |down, lane, idx, word: &[u8], score: equity::Equity| {
        if failure.is_some() {
            return false;
        }
        n_cand += 1;
        let adjustment = if opening {
            match opening_adjustment(phase.clone(), game_config, down, idx, word) {
                Ok(value) => value,
                Err(error) => {
                    failure = Some(error);
                    return false;
                }
            }
        } else {
            0
        };
        if walk_scores {
            let mut present = 0u64;
            let mut size = 0;
            let mut blanked = false;
            for &tile in word {
                if tile != 0 {
                    let letter = tile & 0x7f;
                    tally[usize::from(letter)] += 1;
                    present |= 1 << letter;
                    size += 1;
                    blanked |= tile != letter;
                }
            }
            let at = lat.rank_present_in_lattice(present, tally, size) as usize;
            // a play of no blank offers nothing its tiles' best earlier
            // play, less what its blanks cost it, already holds in each
            // cell
            if !blanked && (size > rack_size || score.raw() + adjustment <= variants.floor(at)) {
                return false;
            }
            variants.at = (!blanked).then_some(at);
        }
        let (real_score, num_placed) = play_scorer::score_and_blank_deltas_crossed(
            board_snapshot,
            cross,
            down,
            lane,
            idx,
            word,
            placed,
        );
        let real_score = equity::Equity::new(real_score + adjustment);
        let placed = &mut placed[..num_placed];
        let recorded = if walk_scores {
            census::record_blank_variants::<true>(
                lat,
                sheet,
                real_score,
                placed,
                unseen_tally,
                num_blanks_eff,
                &mut variants,
            )
        } else {
            census::record_blank_variants::<false>(
                lat,
                sheet,
                real_score,
                placed,
                unseen_tally,
                num_blanks_eff,
                &mut variants,
            )
        };
        if let Err(error) = recorded {
            failure = Some(error);
        }
        false // never keep the move
    };
    // the snapshot holds no tables, so the lean arm alone runs it
    let Some((part, pause)) = part else {
        move_generator.gen_census_sheet_lean(
            &params,
            movegen::PlacePredicate::Dyn(&mut found),
            klv::AdjustLeave::Identity,
            movegen::EquityPredicate::RejectAll,
        )?;
        return failure.map_or(Ok(n_cand), Err);
    };
    part.begun = true;
    part.lanes = 1;
    while part.lane < part.lanes {
        let placements = move_generator.gen_census_sheet_part(
            &params,
            movegen::PlacePredicate::Dyn(&mut found),
            (u128::MAX, u128::MAX),
            NODES_PAUSE_AFTER,
            &mut part.part,
        );
        // a joined game's placement is walked from each of its left ends
        match part.part.stopped_in() {
            Some((placement, end)) => {
                let end = if walk_scores { end } else { 0 };
                let within = f64::from(end) / (rack_size + 1) as f64;
                part.share = (f64::from(placement) + within) / placements as f64;
            }
            None => part.next(),
        }
        if pause() {
            return failure.map_or(Ok(n_cand), Err);
        }
    }
    part.end();
    match failure {
        Some(error) => Err(error),
        None => Ok(n_cand),
    }
}

// what a move shows of the tiles it came from: the tiles it placed (none for a
// pass), or only how many it exchanged
pub enum MoveTiles<'a> {
    Placed(&'a [u8]),
    Exchanged(usize),
}

// ln C(n, k) for every n up to a pool's size
pub struct LnBinom {
    ln_fact: Vec<f64>,
}

impl LnBinom {
    #[inline]
    pub fn new(max_n: usize) -> Self {
        let mut ln_fact = Vec::with_capacity(max_n + 1);
        ln_fact.push(0.0);
        for i in 1..=max_n {
            ln_fact.push(ln_fact[i - 1] + (i as f64).ln());
        }
        Self { ln_fact }
    }

    #[inline(always)]
    pub fn ln_binom(&self, n: usize, k: usize) -> f64 {
        self.ln_fact[n] - self.ln_fact[k] - self.ln_fact[n - k]
    }
}

// every tally of m tiles that avail holds, to f; cap[t] is how many tiles
// avail holds from letter t on
#[inline]
pub fn each_tally_of_size(
    avail: &[u8],
    cap: &[usize],
    t: usize,
    left: usize,
    cur: &mut [u8],
    f: &mut impl FnMut(&[u8]),
) {
    if t == avail.len() {
        if left == 0 {
            f(cur);
        }
        return;
    }
    if cap[t] < left {
        return;
    }
    for c in 0..=(avail[t] as usize).min(left) {
        cur[t] = c as u8;
        each_tally_of_size(avail, cap, t + 1, left - c, cur, f);
    }
    cur[t] = 0;
}

pub struct ObservedMove<'a> {
    pub tiles: MoveTiles<'a>,
    pub value: i32,
}

// the board's half of an inference: what each multiset of the pool, played,
// can score at best (the census sheet), and what each multiset is worth kept
pub struct InferSheet<'a> {
    pub lat: &'a census::MultisetLattice,
    pub sheet: &'a [i32],
    pub leave: &'a [i32],
    pub ln_binom: &'a LnBinom,
}

// how many tallies of m tiles avail holds
#[inline]
pub fn count_tallies_of_size(avail: &[u8], m: usize) -> usize {
    count_tallies_of_size_in(avail, m, &mut Vec::new())
}

// the same, counted in ways, whose memory is kept
#[inline]
pub fn count_tallies_of_size_in(avail: &[u8], m: usize, ways: &mut Vec<usize>) -> usize {
    count_tallies_up_to(avail.iter().copied(), m, ways);
    ways[m]
}

// ways[k]: how many tallies of k tiles avail holds, for k up to m
#[inline(always)]
fn count_tallies_up_to(avail: impl Iterator<Item = u8>, m: usize, ways: &mut Vec<usize>) {
    ways.clear();
    ways.resize(m + 1, 0);
    ways[0] = 1;
    for a in avail {
        for k in (1..=m).rev() {
            ways[k] += (1..=(a as usize).min(k))
                .map(|c| ways[k - c])
                .sum::<usize>();
        }
    }
}

// every tally of m tiles that avail holds, by the counts of its first k
// letters: f(those counts, the tiles the letters after draw), each prefix
// once, in the order each_tally_of_size reaches them; the tallies of a prefix
// are the ones each_tally_of_size walks from letter k with cur holding the
// prefix
#[inline]
pub fn each_prefix_of_size(
    avail: &[u8],
    cap: &[usize],
    t: usize,
    k: usize,
    left: usize,
    cur: &mut [u8],
    f: &mut impl FnMut(&[u8], usize),
) {
    if cap[t] < left {
        return;
    }
    if t == k {
        f(&cur[..k], left);
        return;
    }
    for c in 0..=(avail[t] as usize).min(left) {
        cur[t] = c as u8;
        each_prefix_of_size(avail, cap, t + 1, k, left - c, cur, f);
    }
    cur[t] = 0;
}

// each_prefix_of_size, each prefix cut once it has at most this many tallies;
// ways is scratch
fn each_prefix_of_at_most(
    avail: &[u8],
    cap: &[usize],
    (m, most): (usize, usize),
    cur: &mut [u8],
    ways: &mut Vec<usize>,
    f: &mut impl FnMut(&[u8], usize),
) {
    // the tallies of n tiles from letter t on, at t * (m + 1) + n
    ways.clear();
    ways.resize((avail.len() + 1) * (m + 1), 0);
    ways[avail.len() * (m + 1)] = 1;
    for (t, &a) in avail.iter().enumerate().rev() {
        for n in 0..=m {
            ways[t * (m + 1) + n] = (0..=usize::from(a).min(n))
                .map(|c| ways[(t + 1) * (m + 1) + n - c])
                .sum();
        }
    }
    each_prefix_in(avail, cap, 0, (m, m + 1, most), cur, ways, f);
}

fn each_prefix_in(
    avail: &[u8],
    cap: &[usize],
    t: usize,
    (left, row, most): (usize, usize, usize),
    cur: &mut [u8],
    ways: &[usize],
    f: &mut impl FnMut(&[u8], usize),
) {
    if cap[t] < left {
        return;
    }
    if t == avail.len() || ways[t * row + left] <= most {
        f(&cur[..t], left);
        return;
    }
    for c in 0..=usize::from(avail[t]).min(left) {
        cur[t] = c as u8;
        each_prefix_in(avail, cap, t + 1, (left - c, row, most), cur, ways, f);
    }
    cur[t] = 0;
}

// weigh_racks weighs the racks on the threads it is given once they number
// this many; fewer are weighed before as many threads could start
pub const WEIGH_ACROSS_THREADS_FROM: usize = 1024;

// the buffers weigh_racks and weigh_racks_by_generation work in, kept from one
// call to the next so that a call on one thread allocates nothing once they
// have grown: the tiles left to draw, none placed, the tiles from each letter
// on, the tally drawn, the rack, its tiles, and the counts of tallies; and on
// threads, the prefixes (k tiles each) with the tiles each leaves to draw,
// each thread's lane, and the order the lanes' records go to f in (a prefix's
// index, its lane, and where its records are there)
#[derive(Default)]
pub struct WeighScratch {
    avail: Vec<u8>,
    none_placed: Vec<u8>,
    cap: Vec<usize>,
    cur: Vec<u8>,
    rack: Vec<u8>,
    rack_tiles: Vec<u8>,
    ways: Vec<usize>,
    prefixes: Vec<u8>,
    lefts: Vec<usize>,
    ends: Vec<usize>, // where each prefix ends, in weigh_racks's
    lanes: Vec<WeighLane>,
    order: Vec<(usize, usize, std::ops::Range<usize>)>,
}

// a thread's lists in weigh_racks: its tally drawn, its rack, the records it
// weighed, and each prefix it took with where its records are
struct WeighLane {
    cur: Vec<u8>,
    rack: Vec<u8>,
    out: Vec<(u32, f64, i32, u32)>,
    found: Vec<(usize, std::ops::Range<usize>)>,
    sums: ReplySums, // what it weighed in reply_sums
}

impl WeighLane {
    const fn new() -> Self {
        Self {
            cur: Vec::new(),
            rack: Vec::new(),
            out: Vec::new(),
            found: Vec::new(),
            sums: ReplySums {
                deals: 0,
                equity: 0,
                squares: 0,
                bingos: 0,
            },
        }
    }
}

impl WeighScratch {
    #[inline(always)]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn begin(&mut self, pool: &[u8], tiles: &MoveTiles<'_>, rack_size: usize) -> usize {
        let num_letters = pool.len();
        self.avail.clear();
        self.avail.extend_from_slice(pool);
        self.none_placed.clear();
        self.none_placed.resize(num_letters, 0);
        let left = match *tiles {
            MoveTiles::Placed(placed) => {
                for (a, &p) in self.avail.iter_mut().zip(placed) {
                    *a -= p;
                }
                rack_size - placed.iter().map(|&c| c as usize).sum::<usize>()
            }
            MoveTiles::Exchanged(_) => rack_size,
        };
        self.cap.clear();
        self.cap.resize(num_letters + 1, 0);
        for t in (0..num_letters).rev() {
            self.cap[t] = self.cap[t + 1] + self.avail[t] as usize;
        }
        self.cur.clear();
        self.cur.resize(num_letters, 0);
        self.rack.clear();
        self.rack.resize(num_letters, 0);
        left
    }
}

pub type Pause<'p> = &'p (dyn Fn() -> bool + Sync);

// the most bytes of items halved in one step
const HALVED_AT_ONCE: usize = if cfg!(test) { 1 << 10 } else { 1 << 25 };

// how many times items are halved to be sorted, a step a half, until each has
// few enough of them to sort in one; none where they are too many to halve in
// a step, which a heap sorts
fn halvings<T>(items: &[T]) -> Option<u32> {
    (size_of_val(items) <= HALVED_AT_ONCE).then(|| {
        items
            .len()
            .div_ceil(PAUSE_AFTER)
            .max(1)
            .next_power_of_two()
            .ilog2()
    })
}

// the steps sort_in_steps takes
pub(crate) fn steps_to_sort<T>(items: &[T]) -> usize {
    match halvings(items) {
        Some(times) => (2 << times) - 1,
        None => items.len() / 2 + items.len() - 1,
    }
}

// items put in order in place, from the step at on, which moves on: false,
// once told to pause
pub(crate) fn sort_in_steps<T>(
    items: &mut [T],
    order: impl Fn(&T, &T) -> std::cmp::Ordering,
    (at, pause): (&mut usize, impl Fn() -> bool),
) -> bool {
    let steps = steps_to_sort(items);
    if let Some(times) = halvings(items) {
        while *at < steps {
            // the halves are numbered from 1, those of n being 2n and 2n + 1
            let halved = (*at + 1).ilog2();
            let nth = *at + 1 - (1 << halved);
            let start = |nth: usize, halved: u32| (nth * items.len()) >> halved;
            let (from, to) = (start(nth, halved), start(nth + 1, halved));
            let middle = start(2 * nth + 1, halved + 1) - from;
            let some = &mut items[from..to];
            match halved < times {
                true => {
                    some.select_nth_unstable_by(middle, &order);
                }
                false => some.sort_unstable_by(&order),
            }
            *at += 1;
            if *at < steps && pause() {
                return false;
            }
        }
        return true;
    }
    let half = items.len() / 2;
    while *at < steps {
        // the heap made from its last parent back, then its greatest let out
        let (mut from, end) = match at.checked_sub(half) {
            None => (half - 1 - *at, items.len()),
            Some(out) => {
                let end = items.len() - 1 - out;
                items.swap(0, end);
                (0, end)
            }
        };
        while let Some(child) = (2 * from + 1..end.min(2 * from + 3))
            .max_by(|&a, &b| order(&items[a], &items[b]))
            .filter(|&child| order(&items[from], &items[child]).is_lt())
        {
            items.swap(from, child);
            from = child;
        }
        *at += 1;
        if at.is_multiple_of(PAUSE_AFTER) && *at < steps && pause() {
            return false;
        }
    }
    true
}

// how far an inference is that InferTables holds the rest of
pub struct Partway {
    stage: Stage,
    sheet: SheetPart,
    weighed: usize,               // chunks of racks, or racks generated
    generating: movegen::GenPart, // the next of those
    racks: u64,                   // racks weighed
    all: u64,                     // racks to weigh, or more
    g0: i32,
    kept: usize,            // racks whose keeps are weighed
    made: bool,             // the room to sum the keeps begun
    rising: bool,           // the leaves so far each came after the last
    summed: (usize, usize), // of sum_over_holders, or the leaves counted
    packed: usize,          // leaves
    carry: CarryAt,
}

#[derive(PartialEq)]
enum Stage {
    Begin,
    Weigh,
    Keep,
    Pack,
    Carry,
}

// the racks, or the leaves, gone through before asking whether to pause
pub(crate) const PAUSE_AFTER: usize = if cfg!(test) { 1 << 4 } else { 1 << 10 };

// how many of these to go through at a time
fn at_a_time(all: usize, pause: Option<Pause<'_>>) -> usize {
    match pause {
        Some(_) => PAUSE_AFTER,
        None => all.max(1),
    }
}

// whether to pause after so many of them
#[inline(always)]
pub(crate) fn paused_after(done: usize, pause: Option<Pause<'_>>) -> bool {
    pause.is_some_and(|pause| done.is_multiple_of(PAUSE_AFTER) && pause())
}

// items in order, in place: whether they are, or it was told to pause
#[inline(always)]
pub(crate) fn sort_in_parts<T>(
    items: &mut [T],
    order: impl Fn(&T, &T) -> std::cmp::Ordering,
    (at, pause): (&mut usize, Option<Pause<'_>>),
) -> bool {
    match pause {
        None => {
            items.sort_unstable_by(order);
            true
        }
        Some(pause) => sort_in_steps(items, order, (at, pause)),
    }
}

impl Partway {
    pub fn begin() -> Self {
        Self {
            stage: Stage::Begin,
            sheet: SheetPart::default(),
            weighed: 0,
            generating: movegen::GenPart::default(),
            racks: 0,
            all: 0,
            g0: i32::MAX,
            made: false,
            rising: true,
            kept: 0,
            summed: (0, 0),
            packed: 0,
            carry: CarryAt::begin(),
        }
    }

    // the racks to weigh, or more, 0 before they are counted
    #[inline(always)]
    pub fn all_racks(&self) -> u64 {
        self.all
    }

    // the racks weighed so far
    #[inline(always)]
    pub fn racks(&self) -> u64 {
        self.racks
    }

    // the share of the board's plays listed, all where none need be
    pub fn walked(&self) -> f64 {
        match self.stage {
            Stage::Begin => self.sheet.walked(),
            Stage::Weigh | Stage::Keep | Stage::Pack | Stage::Carry => 1.0,
        }
    }
}

// how many racks an inference of this move weighs, 0 where the move tells
// nothing; refused where the board or the watcher holds tiles the move places
pub fn count_racks<M: movegen::Moves>(
    game_config: &game_config::GameConfig,
    (board_tiles, watcher_rack): (&[u8], &[u8]),
    (play, known): (&movegen::Play, &[u8]),
    weigh_passes: bool,
) -> error::Returns<u64> {
    let mut pool = Vec::new();
    game_config.tiles_off_board_of::<M::Scorer>(board_tiles, &mut pool)?;
    game_config.take_rack(&mut pool, watcher_rack)?;
    let rack_size = usize::from(game_config.rack_size());
    let pool_size = pool.iter().map(|&count| usize::from(count)).sum::<usize>();
    if pool_size <= rack_size {
        return Ok(0);
    }
    let bag = pool_size - rack_size;
    let tally = |tiles: &mut dyn Iterator<Item = u8>| {
        let mut tally = vec![0u8; pool.len()];
        for tile in tiles {
            *(tally.get_mut(usize::from(tile))).ok_or("no such tile")? += 1;
        }
        Ok::<_, error::BoxAnyError>(tally)
    };
    let (exchanged, placed) = match play {
        movegen::Play::Exchange { tiles } => (tiles.len(), tally(&mut std::iter::empty())?),
        movegen::Play::Place { word, .. } => {
            let mut placed = (word.iter().filter(|&&tile| tile != 0))
                .map(|&tile| <M::Scorer as play_scorer::Scores>::held_tile(tile));
            (0, tally(&mut placed)?)
        }
    };
    if placed
        .iter()
        .zip(&pool)
        .any(|(placed, unseen)| placed > unseen)
    {
        return_error!("the move places tiles the watcher holds or the board has".into());
    }
    let num_placed = placed
        .iter()
        .map(|&count| usize::from(count))
        .sum::<usize>();
    let tells = match exchanged {
        0 => num_placed < bag && (num_placed != 0 || weigh_passes),
        _ => game_config.bag_allows_exchange(bag),
    };
    if !tells {
        return Ok(0);
    }
    let mut held = placed;
    if M::infers_by_rack() {
        for (held, known) in held.iter_mut().zip(tally(&mut known.iter().copied())?) {
            *held = known.max(*held);
        }
    }
    let num_held = held.iter().map(|&count| usize::from(count)).sum::<usize>();
    if num_held > rack_size || held.iter().zip(&pool).any(|(held, unseen)| held > unseen) {
        return Ok(0);
    }
    for (unseen, held) in pool.iter_mut().zip(held) {
        *unseen -= held;
    }
    Ok(count_tallies_of_size(&pool, rack_size - num_held) as u64)
}

// weigh_racks cuts the racks into at least this many chunks a thread, so that
// the threads end close together though the chunks are uneven
const CHUNKS_A_THREAD: usize = 8;

// every full rack the pool can deal that could have made the move, to f(rank
// of the rack, ln of its chance to be dealt, the equity it gives up by making
// the move, rank of the leave it keeps). The gap is the rack's best equity on
// the board minus the move's: the move's value plus what it keeps, for a
// placed move; the best that exchanging so many tiles keeps, for an exchange
// (the first such leave in the lattice's order on a tie; nothing, for an
// exchange of more tiles than a rack holds). The best is over the moves that
// are not a pass, and the move itself: a hasty mover never passes while it can
// move, a simmer may, so a pass gives up the rack's best move over keeping it
// all, and nothing when the rack had no move. Weighed on this many threads
// when they are many, in chunks, and handed to f in the one thread's order.
#[inline]
pub fn weigh_racks(
    is: &InferSheet<'_>,
    pool: &[u8],
    tiles: MoveTiles<'_>,
    move_value: i32,
    threads: usize,
    scratch: &mut WeighScratch,
    f: &mut impl FnMut(u32, f64, i32, u32),
) -> error::Returns<()> {
    weigh_racks_from::<false>(is, pool, (tiles, move_value), threads, scratch, f, None)?;
    Ok(())
}

// weigh_racks, or, SPLIT, census::TIED for the leave of an exchange's rack
// that could keep several worth the most, its chance to be split evenly over
// them (ln_share); given from, it starts at that chunk, stops when told to
// pause, and moves from on: whether every rack is weighed
#[inline]
fn weigh_racks_from<const SPLIT: bool>(
    is: &InferSheet<'_>,
    pool: &[u8],
    (tiles, move_value): (MoveTiles<'_>, i32),
    threads: usize,
    scratch: &mut WeighScratch,
    f: &mut impl FnMut(u32, f64, i32, u32),
    from: Option<(&mut usize, Pause<'_>)>,
) -> error::Returns<bool> {
    let threads = if cfg!(target_family = "wasm") {
        1
    } else {
        threads
    };
    let lat = is.lat;
    let num_letters = lat.num_letters();
    let rack_size = lat.rack_size();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let ln_deals = is.ln_binom.ln_binom(pool_size, rack_size);
    let left = scratch.begin(pool, &tiles, rack_size);
    let WeighScratch {
        avail,
        none_placed,
        cap,
        cur,
        rack,
        ways,
        prefixes,
        lefts,
        ends,
        lanes,
        order,
        ..
    } = scratch;
    let (avail, cap) = (&avail[..], &cap[..]);
    let placed = match tiles {
        MoveTiles::Placed(placed) => placed,
        MoveTiles::Exchanged(_) => &none_placed[..],
    };
    let passed = matches!(tiles, MoveTiles::Placed(placed) if placed.iter().all(|&c| c == 0));
    let all_tie = match tiles {
        MoveTiles::Exchanged(n) if SPLIT => one_worth(lat, is.leave, rack_size.saturating_sub(n)),
        _ => None,
    };
    // one rack, from the tiles it drew (rack is its scratch), to what f takes
    let weigh = |drawn: &[u8], rack: &mut [u8], f: &mut dyn FnMut(u32, f64, i32, u32)| {
        for (r, (&d, &p)) in rack.iter_mut().zip(drawn.iter().zip(placed)) {
            *r = d + p;
        }
        let rank = lat.rank_in_lattice(rack);
        let mut best = census::best_equity_of(lat, is.sheet, is.leave, rack).raw();
        if passed {
            best = best.max(is.leave[rank as usize]);
        }
        let ln_prior = rack
            .iter()
            .zip(pool)
            .map(|(&r, &u)| is.ln_binom.ln_binom(u as usize, r as usize))
            .sum::<f64>()
            - ln_deals;
        let (value, kept) = match tiles {
            MoveTiles::Placed(_) => {
                let kept = lat.rank_in_lattice(drawn);
                (move_value + is.leave[kept as usize], kept)
            }
            MoveTiles::Exchanged(n) if SPLIT => {
                let keep = rack_size.saturating_sub(n);
                match all_tie {
                    Some(value) => (value, census::TIED),
                    None => census::lone_best_keep_in_lattice(lat, is.leave, rack, keep),
                }
            }
            MoveTiles::Exchanged(n) => {
                let (value, kept) =
                    census::best_keep_in_lattice(lat, is.leave, rack, rack_size.saturating_sub(n));
                (value.raw(), kept)
            }
        };
        f(rank, ln_prior, best - value, kept);
    };
    if from.is_none()
        && (threads <= 1 || count_tallies_of_size_in(avail, left, ways) < WEIGH_ACROSS_THREADS_FROM)
    {
        each_tally_of_size(avail, cap, 0, left, cur, &mut |drawn| {
            weigh(drawn, rack, f);
        });
        return Ok(true);
    }
    let threads = threads.max(1);
    cur.clear();
    cur.resize(num_letters, 0);
    let mut k = 1;
    loop {
        prefixes.clear();
        lefts.clear();
        ends.clear();
        let mut add = |prefix: &[u8], left| {
            prefixes.extend_from_slice(prefix);
            lefts.push(left);
            ends.push(prefixes.len());
        };
        if from.is_some() {
            let most = (left, WEIGH_ACROSS_THREADS_FROM);
            each_prefix_of_at_most(avail, cap, most, cur, ways, &mut add);
            break;
        }
        each_prefix_of_size(avail, cap, 0, k, left, cur, &mut add);
        if lefts.len() >= threads * CHUNKS_A_THREAD || k >= num_letters {
            break;
        }
        k += 1;
    }
    let ends = &ends[..];
    let (prefixes, lefts) = (&prefixes[..], &lefts[..]);
    if lanes.len() < threads {
        lanes.resize_with(threads, WeighLane::new);
    }
    let (first, pause) = match from {
        Some((first, pause)) => (first, Some(pause)),
        None => (&mut 0, None),
    };
    let begun = *first;
    let next = std::sync::atomic::AtomicUsize::new(begun);
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    let on_lane = |lane: &mut WeighLane| {
        let WeighLane {
            cur,
            rack,
            out,
            found,
            ..
        } = lane;
        cur.clear();
        cur.resize(num_letters, 0);
        rack.clear();
        rack.resize(num_letters, 0);
        out.clear();
        found.clear();
        while next.load(relaxed) == begun || !pause.is_some_and(|pause| pause()) {
            let i = next.fetch_add(1, relaxed);
            let Some(&left) = lefts.get(i) else {
                break;
            };
            let prefix = &prefixes[i.checked_sub(1).map_or(0, |before| ends[before])..ends[i]];
            cur.fill(0);
            cur[..prefix.len()].copy_from_slice(prefix);
            let start = out.len();
            each_tally_of_size(avail, cap, prefix.len(), left, cur, &mut |drawn| {
                weigh(drawn, rack, &mut |rank, ln_prior, gap, kept| {
                    out.push((rank, ln_prior, gap, kept));
                });
            });
            found.push((i, start..out.len()));
        }
    };
    if let [lane] = &mut lanes[..threads] {
        on_lane(lane);
    } else {
        let on_lane = &on_lane;
        parallelism::fill_all((lanes[..threads].iter_mut()).map(|lane| move || on_lane(lane)))?;
    }
    order.clear();
    for (at, lane) in lanes[..threads].iter().enumerate() {
        order.extend((lane.found.iter()).map(|(i, records)| (*i, at, records.clone())));
    }
    order.sort_unstable_by_key(|(i, ..)| *i);
    for (_, at, records) in order.iter() {
        for &(rank, ln_prior, gap, kept) in &lanes[*at].out[records.clone()] {
            f(rank, ln_prior, gap, kept);
        }
    }
    *first += order.len();
    Ok(*first >= lefts.len())
}

// what every leave of keep tiles is worth, where there are several, all worth
// the same
fn one_worth(lat: &census::MultisetLattice, leave: &[i32], keep: usize) -> Option<i32> {
    let (&worth, rest) = leave[lat.size_start(keep)..lat.size_start(keep + 1)].split_first()?;
    (!rest.is_empty() && rest.iter().all(|&other| other == worth)).then_some(worth)
}

// the log of each even share of a chance, given as its log
#[inline(always)]
fn ln_share(ln_chance: f64, shares: usize) -> f64 {
    match shares {
        1 => ln_chance,
        shares => ln_chance - (shares as f64).ln(),
    }
}

// weigh_racks, single-threaded, each rack's best equity found by generating
// the rack's own moves on the board instead of reading the census sheet (is's
// sheet is not read): when the move leaves few tiles unseen there are few
// racks, and generating each costs less than building the sheet. As there, the
// best is over the moves that are not a pass; a rack with none (it can neither
// play nor exchange) is valued as the sheet values it, the least it reads: the
// best leave it could keep, from an entry no play reached. Made lean, by the
// lean arm alone, so that a build that runs only that arm (the wasm) need not
// carry the other; it then gives TIED for the leave of an exchange's rack that
// could keep several worth the most. Given from, how many racks are weighed,
// it goes on with the tally scratch holds, stops when told to pause, and moves
// from on: whether every rack is weighed.
#[inline]
pub fn weigh_racks_by_generation<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    M: movegen::Moves,
>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    is: &InferSheet<'_>,
    pool: &[u8],
    ObservedMove {
        tiles,
        value: move_value,
    }: ObservedMove<'_>,
    scratch: &mut WeighScratch,
    (f, from): (
        &mut impl FnMut(u32, f64, i32, u32),
        Option<(&mut usize, &mut movegen::GenPart, Pause<'_>)>,
    ),
) -> error::Returns<bool> {
    let (lat, leave, ln_binom) = (is.lat, is.leave, is.ln_binom);
    let rack_size = lat.rack_size();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let ln_deals = ln_binom.ln_binom(pool_size, rack_size);
    let begun = matches!(&from, Some((from, ..)) if **from > 0);
    let next = std::mem::take(&mut scratch.cur);
    let left = scratch.begin(pool, &tiles, rack_size);
    if begun {
        scratch.cur = next;
    } else {
        fill_last(&scratch.avail, &mut scratch.cur, 0, left);
    }
    let WeighScratch {
        avail,
        none_placed,
        cur,
        rack,
        rack_tiles,
        ..
    } = scratch;
    let placed = match tiles {
        MoveTiles::Placed(placed) => placed,
        MoveTiles::Exchanged(_) => &none_placed[..],
    };
    let passed = matches!(tiles, MoveTiles::Placed(placed) if placed.iter().all(|&c| c == 0));
    let (from, mut parts) = match from {
        Some((from, part, pause)) => (from, Some((part, pause))),
        None => (&mut 0, None),
    };
    let pause = parts.as_ref().map(|&(_, pause)| pause);
    let game_config = board_snapshot.game_config;
    let no_bag = bag_size(board_snapshot.board_tiles, game_config) <= 0;
    // whether it is done, not left off
    let mut weigh = |drawn: &[u8]| -> error::Returns<bool> {
        for (r, (&d, &p)) in rack.iter_mut().zip(drawn.iter().zip(placed)) {
            *r = d + p;
        }
        let rank = lat.rank_in_lattice(rack);
        rack_tiles.clear();
        rack_tiles.extend(
            (0u8..)
                .zip(rack.iter())
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        let params = movegen::GenMovesParams {
            board_snapshot,
            rack: rack_tiles,
            max_gen: 1,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        match &mut parts {
            Some(parts) if LEAN => {
                if !move_generator.gen_best_part(
                    &params,
                    movegen::ANYWHERE,
                    (&mut *parts.0, parts.1),
                )? {
                    return Ok(false);
                }
            }
            _ => move_generator.gen_best::<LEAN, _, _>(&params, None)?,
        }
        let top = move_generator.plays().first().ok_or("no move generated")?;
        let mut best = match &top.play {
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                i32::MIN / 4
                    + (0..=rack_tiles.len())
                        .map(|keep| census::best_keep_in_lattice(lat, leave, rack, keep).0)
                        .max()
                        .unwrap_or(census::UNPLAYABLE)
                        .raw()
            }
            _ => top.equity.raw(),
        };
        let ln_prior = rack
            .iter()
            .zip(pool)
            .map(|(&r, &u)| ln_binom.ln_binom(u as usize, r as usize))
            .sum::<f64>()
            - ln_deals;
        let (value, kept) = match tiles {
            MoveTiles::Placed(_) => {
                let kept = lat.rank_in_lattice(drawn);
                let worth = match no_bag {
                    true => kept_with_no_bag::<M::Scorer>(game_config, drawn, passed),
                    false => leave[kept as usize],
                };
                if passed {
                    best = best.max(worth);
                }
                (move_value + worth, kept)
            }
            MoveTiles::Exchanged(n) if LEAN => {
                let keep = rack_size.saturating_sub(n);
                census::lone_best_keep_in_lattice(lat, leave, rack, keep)
            }
            MoveTiles::Exchanged(n) => {
                let (value, kept) =
                    census::best_keep_in_lattice(lat, leave, rack, rack_size.saturating_sub(n));
                (value.raw(), kept)
            }
        };
        f(rank, ln_prior, best - value, kept);
        Ok(true)
    };
    loop {
        if !weigh(cur)? {
            return Ok(false);
        }
        *from += 1;
        if !next_tally(avail, cur) {
            return Ok(true);
        }
        if pause.is_some_and(|pause| pause()) {
            return Ok(false);
        }
    }
}

// the census sheet for the pool on this board: every multiset of the pool, the
// best it can score played, floored at 0 when it could be exchanged instead.
// Playing nothing is no entry at all: weigh_racks weighs a pass itself.
#[inline]
pub fn infer_sheet_for<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_tiles: &[u8],
    tables: SpellTables<'_, N, L>,
    pool: &[u8],
    can_exchange: bool,
    scratch: (&mut Vec<u8>, &mut Vec<(u8, i32)>),
    sheet: &mut Vec<i32>,
) -> error::Returns<()> {
    let sheet = (sheet, None);
    infer_sheet_part(
        move_generator,
        board_tiles,
        tables,
        (pool, can_exchange),
        scratch,
        sheet,
    )?;
    Ok(())
}

// infer_sheet_for, from where part says it paused: whether it is filled
#[inline]
fn infer_sheet_part<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_tiles: &[u8],
    tables: SpellTables<'_, N, L>,
    (pool, can_exchange): (&[u8], bool),
    scratch: (&mut Vec<u8>, &mut Vec<(u8, i32)>),
    (sheet, mut part): (&mut Vec<i32>, Option<(&mut SheetPart, Pause<'_>)>),
) -> error::Returns<bool> {
    let lat = tables.lat;
    let game_config = tables.game_config;
    let rack_size = lat.rack_size();
    let pause = part.as_ref().map(|&(_, pause)| pause);
    if part.is_none() && sheet.len() == lat.len() {
        match can_exchange {
            true => sheet.fill(0),
            false => sheet.fill(i32::MIN / 4),
        }
    } else {
        if !part
            .as_mut()
            .is_some_and(|(part, _)| std::mem::replace(&mut part.made, true))
        {
            sheet.clear();
        }
        let grown = match can_exchange {
            true => grow(sheet, lat.len(), 0, pause)?,
            false => grow(sheet, lat.len(), i32::MIN / 4, pause)?,
        };
        if !grown {
            return Ok(false);
        }
    }
    let spelled = SpellPool {
        unseen_tally: pool,
        num_blanks_eff: usize::from(pool.first().copied().unwrap_or(0)).min(rack_size),
        rack_size,
        phase: BoardPhase::of_board(board_tiles, game_config),
    };
    if let Some((part, pause)) = part {
        let at = (&mut *part, pause);
        move_generator.fill_sheet_part(board_tiles, tables, spelled, scratch, sheet, at)?;
        if !part.ended {
            return Ok(false);
        }
    } else {
        move_generator.fill_sheet(board_tiles, tables, spelled, scratch, sheet)?;
    }
    sheet[lat.size_start(0)] = i32::MIN / 4;
    Ok(true)
}

// the tiles a move places, as a tally (a blank as tile 0), or how many it
// exchanges; and its value as the census sheet values it: its score, with the
// opening's adjustment
#[inline]
pub fn move_tiles_and_value<S: play_scorer::Scores, N: kwg::Node, L: kwg::Node>(
    scorer: &mut S,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    play: &movegen::Play,
    placed: &mut [u8],
) -> error::Returns<(Option<usize>, i32)> {
    let score = || scorer.compute_score(board_snapshot, play);
    move_tiles_and_value_by::<S, _, _>(score, board_snapshot, play, placed)
}

// the same, of a placement's score
#[inline(always)]
fn move_tiles_and_value_by<S: play_scorer::Scores, N: kwg::Node, L: kwg::Node>(
    score: impl FnOnce() -> i32,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    play: &movegen::Play,
    placed: &mut [u8],
) -> error::Returns<(Option<usize>, i32)> {
    placed.iter_mut().for_each(|c| *c = 0);
    Ok(match play {
        movegen::Play::Exchange { tiles } => {
            if tiles.is_empty() {
                (None, 0)
            } else {
                (Some(tiles.len()), 0)
            }
        }
        movegen::Play::Place {
            down, idx, word, ..
        } => {
            for &tile in word.iter() {
                if tile != 0 {
                    placed[usize::from(S::held_tile(tile))] += 1;
                }
            }
            let game_config = board_snapshot.game_config;
            let phase = BoardPhase::of_board(board_snapshot.board_tiles, game_config);
            (
                None,
                score() + opening_adjustment_of::<S>(phase, game_config, *down, *idx, word)?,
            )
        }
    })
}

// fuzz, given in points, in the equity's own units. 0 is the exact limit, so
// only NaN and a fuzz below 0 are refused.
#[inline]
pub fn equity_fuzz(fuzz: f64) -> error::Returns<f64> {
    if fuzz.is_nan() || fuzz < 0.0 {
        return_error!(format!("fuzz {fuzz} is not 0 or more"));
    }
    Ok(fuzz * f64::from(equity::SCALE))
}

// for a rack that gives up gap, where g0 is the smallest gap of the racks that
// make the move: the log of the factor on its chance to be dealt, which is
// -(gap - g0) / fuzz, a gap below 0 counting as 0. At fuzz 0, its limit: 0 at
// the smallest gap, and minus infinity above it. The move may be no rack's
// best, so g0 may be above 0: fuzz 0 then keeps the racks closest to their
// best, not none; above fuzz 0, g0 cancels when the weights are normalized
#[inline(always)]
pub fn fuzz_ln_weight(gap: i32, g0: i32, fuzz: f64) -> f64 {
    let d = gap.max(0) - g0;
    if fuzz == 0.0 {
        if d == 0 { 0.0 } else { f64::NEG_INFINITY }
    } else {
        -f64::from(d) / fuzz
    }
}

// each rack (rank, ln of its chance to be dealt, gap) as (weight, chance to be
// dealt, rank, gap); each weight is taken against the smallest gap, so none
// underflows to 0
#[inline]
pub fn weigh_by_fuzz(racks: &[(u32, f64, i32)], fuzz: f64) -> Vec<(f64, f64, u32, i32)> {
    let g0 = racks
        .iter()
        .map(|&(_, _, gap)| gap.max(0))
        .min()
        .unwrap_or(0);
    racks
        .iter()
        .map(|&(rank, ln_prior, gap)| {
            let prior = ln_prior.exp();
            (
                prior * fuzz_ln_weight(gap, g0, fuzz).exp(),
                prior,
                rank,
                gap,
            )
        })
        .collect()
}

// each leave the racks (the leave each kept, its gap, and the log of its
// chance to be dealt) kept, in the lattice's order, with the sum of their
// weights as weigh_by_fuzz gives them, added in the order the racks come; a
// rack of weight 0 (fuzz 0 keeps only the racks closest to their best) adds
// nothing. It starts and stops as weights_by_keep does, g0 (the smallest gap)
// found first; rising is whether each leave so far comes after the one before
#[inline]
fn weights_by_leave(
    racks: &[(u32, i32, f64)],
    (g0, fuzz): (&mut i32, f64),
    weighed: &mut Vec<(u32, usize, f64)>,
    (from, rising, pause): (&mut usize, &mut bool, Option<Pause<'_>>),
) -> bool {
    if *from == 0 {
        *rising = true;
        *g0 = racks
            .iter()
            .map(|&(_, gap, _)| gap.max(0))
            .min()
            .unwrap_or(0);
        weighed.clear();
        weighed.reserve(racks.len());
    }
    let g0 = *g0;
    let each = at_a_time(racks.len(), pause);
    while *from < racks.len() {
        let to = (*from + each).min(racks.len());
        let last = weighed.len().saturating_sub(1);
        weighed.extend((*from..).zip(&racks[*from..to]).filter_map(
            |(at, &(kept, gap, ln_prior))| {
                let weight = ln_prior.exp() * fuzz_ln_weight(gap, g0, fuzz).exp();
                (weight > 0.0).then_some((kept, at, weight))
            },
        ));
        *rising = *rising && weighed[last..].is_sorted_by(|a, b| a.0 < b.0);
        *from = to;
        if pause.is_some_and(|pause| pause()) {
            return false;
        }
    }
    if !*rising {
        sum_by_leave(weighed);
    }
    true
}

// each leave once, its weights added in the order of their places
#[inline]
fn sum_by_leave(weighed: &mut Vec<(u32, usize, f64)>) {
    weighed.sort_unstable_by_key(|&(kept, at, _)| (kept, at));
    weighed.dedup_by(|later, first| {
        let same = later.0 == first.0;
        if same {
            first.2 += later.2;
        }
        same
    });
}

// every keep of this many tiles the rack (a tally) holds, to f(rank of the
// keep, its gap): the rack's best equity less what the keep is worth
#[inline]
fn each_keep(
    lat: &census::MultisetLattice,
    leave: &[i32],
    (rack, items, after): (&[u8], &mut Vec<(u8, u8)>, &mut Vec<usize>),
    best: i32,
    keep: usize,
    f: &mut impl FnMut(u32, i32),
) {
    items_of(rack, items, after);
    lat.each_set_of((items, after), keep, &mut |kept| {
        f(kept, best - leave[kept as usize]);
    });
}

// as weights_by_leave, for an exchange keeping keep tiles: each rack (its
// rank, its best equity, and the log of its chance before the move) weighed at
// every keep it holds, each by its own gap, summed by keep in the order the
// racks come in a table of the leaves of that size, so that no list holds a
// rack's every keep: (leave, 0, weight). It starts at the rack from, stops
// when told to pause, and moves from on: whether every rack is weighed
#[inline]
fn weights_by_keep(
    lat: &census::MultisetLattice,
    leave: &[i32],
    racks: &[(u32, i32, f64)],
    (keep, g0, fuzz): (usize, i32, f64),
    scratch: &mut KeepScratch,
    weighed: &mut Vec<(u32, usize, f64)>,
    (from, pause): (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let KeepScratch {
        rack,
        by_keep,
        items,
        after,
        ..
    } = scratch;
    rack.clear();
    rack.resize(lat.num_letters(), 0);
    let start = lat.size_start(keep);
    let end = lat.size_start(keep + 1);
    let ranks = u32::try_from(start)?..u32::try_from(end)?;
    if *from == 0 {
        by_keep.clear();
        by_keep.resize(end - start, 0.0);
    }
    for &(rank, best, ln_prior) in &racks[*from..] {
        lat.unrank_in_lattice(rank as usize, rack);
        let prior = ln_prior.exp();
        each_keep(
            lat,
            leave,
            (rack, items, after),
            best,
            keep,
            &mut |kept, gap| {
                by_keep[kept as usize - start] += prior * fuzz_ln_weight(gap, g0, fuzz).exp();
            },
        );
        *from += 1;
        if paused_after(*from, pause) {
            return Ok(false);
        }
    }
    weighed.clear();
    weighed.extend(
        ranks
            .zip(by_keep.iter())
            .filter(|&(_, &weight)| weight > 0.0)
            .map(|(kept, &weight)| (kept, 0, weight)),
    );
    Ok(true)
}

// as weights_by_leave, for an exchange keeping keep tiles on the lean arm: the
// weight of a rack marked tied, its rank in place of its leave's, split evenly
// over the leaves worth the most that it could keep. It starts and stops as
// weights_by_keep does
#[inline]
fn weights_by_share(
    lat: &census::MultisetLattice,
    leave: &[i32],
    (racks, tied): (&[(u32, i32, f64)], &[bool]),
    (keep, g0, fuzz): (usize, i32, f64),
    scratch: &mut KeepScratch,
    weighed: &mut Vec<(u32, usize, f64)>,
    (made, from, summed, pause): (
        &mut bool,
        &mut usize,
        &mut (usize, usize),
        Option<Pause<'_>>,
    ),
) -> error::Returns<bool> {
    let KeepScratch {
        rack,
        by_keep,
        ties,
        items,
        after,
        counts,
        num_keeps,
        ..
    } = scratch;
    let all_tie = one_worth(lat, leave, keep).is_some();
    rack.clear();
    rack.resize(lat.num_letters(), 0);
    let start = lat.size_start(keep);
    let end = lat.size_start(keep + 1);
    let ranks = u32::try_from(start)?..u32::try_from(end)?;
    // so few racks that to sort them is less than to read a table of the
    // leaves of the size are listed
    let sorting = racks.len() * racks.len().checked_ilog2().unwrap_or(0) as usize;
    if !all_tie && sorting < end - start {
        if *from == 0 {
            weighed.clear();
        }
        for (&(kept, gap, ln_prior), &tied) in racks[*from..].iter().zip(&tied[*from..]) {
            let weight = |ln_prior: f64| ln_prior.exp() * fuzz_ln_weight(gap, g0, fuzz).exp();
            if tied {
                lat.unrank_in_lattice(kept as usize, rack);
                census::best_keeps_in_lattice(lat, leave, rack, keep, ties);
                let weight = weight(ln_share(ln_prior, ties.len()));
                weighed.extend(ties.iter().map(|&kept| (kept, *from, weight)));
            } else {
                weighed.push((kept, *from, weight(ln_prior)));
            }
            *from += 1;
            if paused_after(*from, pause) {
                return Ok(false);
            }
        }
        weighed.retain(|&(_, _, weight)| weight > 0.0);
        sum_by_leave(weighed);
        return Ok(true);
    }
    if *from == 0 {
        let sets = if all_tie {
            lat.size_start(lat.rack_size() + 1) - start
        } else {
            end - start
        };
        if !std::mem::replace(made, true) {
            by_keep.clear();
            by_keep.try_reserve_exact(sets)?;
        }
        if !grow(by_keep, sets, 0.0, pause)? {
            return Ok(false);
        }
        num_keeps.clear();
    }
    for (&(kept, gap, ln_prior), &tied) in racks[*from..].iter().zip(&tied[*from..]) {
        let weigh = |ln_prior: f64| ln_prior.exp() * fuzz_ln_weight(gap, g0, fuzz).exp();
        *from += 1;
        if !tied {
            by_keep[kept as usize - start] += weigh(ln_prior);
            if paused_after(*from, pause) {
                return Ok(false);
            }
            continue;
        }
        lat.unrank_in_lattice(kept as usize, rack);
        if all_tie {
            items_of(rack, items, after);
            counts.clear();
            counts.extend(items.iter().map(|&(_, count)| count));
            let ln_keeps = match num_keeps.get(counts) {
                Some(&ln_keeps) => ln_keeps,
                None => {
                    let mut keeps = 0u32;
                    lat.each_set_of((items, after), keep, &mut |_| keeps += 1);
                    let ln_keeps = f64::from(keeps).ln();
                    num_keeps.insert(counts.clone(), ln_keeps);
                    ln_keeps
                }
            };
            by_keep[kept as usize - start] += weigh(ln_prior - ln_keeps);
        } else {
            census::best_keeps_in_lattice(lat, leave, rack, keep, ties);
            let weight = weigh(ln_share(ln_prior, ties.len()));
            for &kept in ties.iter() {
                by_keep[kept as usize - start] += weight;
            }
        }
        if paused_after(*from, pause) {
            return Ok(false);
        }
    }
    if all_tie {
        if !lat.sum_over_holders(keep, by_keep, (summed, pause)) {
            return Ok(false);
        }
        by_keep.truncate(end - start);
        by_keep.shrink_to_fit();
    }
    weighed.clear();
    weighed.extend(
        ranks
            .zip(by_keep.iter())
            .filter(|&(_, &weight)| weight > 0.0)
            .map(|(kept, &weight)| (kept, 0, weight)),
    );
    Ok(true)
}

// the multiset lattice and its leave table, which every inference on one leave
// table reads, shared by the tables made from it
pub struct InferLeaves {
    lat: std::sync::Arc<census::MultisetLattice>,
    leave: std::sync::Arc<Vec<i32>>,
}

impl InferLeaves {
    // the game config must have passed supports(Op::Inference) at init
    pub fn new<L: kwg::Node>(
        game_config: &game_config::GameConfig,
        klv: &klv::Klv<L>,
    ) -> error::Returns<Self> {
        let lat = census::MultisetLattice::new(
            game_config.alphabet().len() as usize,
            game_config.rack_size() as usize,
        )?;
        let mut leave = lat.dense(0i32)?;
        census::fill_lattice_klv_leaves(&lat, &mut leave, klv);
        Ok(Self {
            lat: lat.into(),
            leave: leave.into(),
        })
    }
}

// the multiset lattice and its leave table, built by one inference and reused
// by the next, the logs of the binomials up to the game's tiles, and the
// scratch space an inference works in: the pool, the tiles the move placed,
// the tiles left after them, the racks weighed, the leaves they kept with
// their weights, a leave as a tally and as tiles, weigh_racks's own, and the
// ways to draw each letter (a reply's, reusing the others for its tallies,
// what the mover holds, and the board after the move)
pub struct InferTables {
    lat: std::sync::Arc<census::MultisetLattice>, // shared with a sim's racks
    leave: std::sync::Arc<Vec<i32>>,              // an InferLeaves's
    ln_binom: LnBinom,
    sheet: Vec<i32>,
    movegen_rack: Vec<u8>,
    blank_deltas: Vec<(u8, i32)>,
    pool: Vec<u8>,
    placed: Vec<u8>,
    avail: Vec<u8>,
    racks: Vec<(u32, i32, f64)>,
    ranks: Vec<u32>, // each rack's own rank, for an exchange on the lean arm
    tied: Vec<bool>, // whether racks holds a rack's own rank there
    weighed: Vec<(u32, usize, f64)>,
    kept: Vec<u8>,
    tiles: Vec<u8>,
    weigh: WeighScratch,
    ways: Vec<u64>,
    keeps: KeepScratch,
    held: HeldScratch,
    carry: CarryScratch,
    replies: Vec<ReplyLane>,
    reply_sums: Vec<ReplySums>,           // reply_to's, a kept leave each
    memory: Option<endgame::MemoryLimit>, // racks weighed one at a time keep to it
}

// a thread's scratch in reply_to: its weigh scratch, ways, and tally, the sums
// of the leaves it took with their places, and an error that stopped it
struct ReplyLane {
    weigh: WeighScratch,
    ways: Vec<u64>,
    tally: Vec<u8>,
    done: Vec<(usize, ReplySums)>,
    failed: Option<error::BoxAnyError>,
}

impl ReplyLane {
    fn new() -> Self {
        Self {
            weigh: WeighScratch::new(),
            ways: Vec::new(),
            tally: Vec::new(),
            done: Vec::new(),
            failed: None,
        }
    }
}

// the scratch an exchange's keeps are summed in: a rack, a keep, each keep's
// weight by its place among the leaves of its size, and a rack's letters with
// the tiles from each on (as each_keep walks them)
#[derive(Default)]
struct KeepScratch {
    rack: Vec<u8>,
    keep: Vec<u8>,
    by_keep: Vec<f64>,
    ties: Vec<u32>, // the leaves a rack could keep that are worth the most
    items: Vec<(u8, u8)>,
    after: Vec<usize>,
    counts: Vec<u8>,
    // by the counts of a rack's tiles, the log of how many keeps it has
    num_keeps: crate::fash::MyHashMap<Vec<u8>, f64>,
}

// a rack's letters, each with its count, and the tiles from each on
#[inline]
fn items_of(rack: &[u8], items: &mut Vec<(u8, u8)>, after: &mut Vec<usize>) {
    items.clear();
    items.extend(
        (0u8..)
            .zip(rack.iter().copied())
            .filter(|&(_, count)| count > 0),
    );
    after.clear();
    after.resize(items.len() + 1, 0);
    for (i, &(_, count)) in items.iter().enumerate().rev() {
        after[i] = after[i + 1] + usize::from(count);
    }
}

impl InferTables {
    // the game config must have passed supports(Op::Inference) at init
    pub fn new<L: kwg::Node>(
        game_config: &game_config::GameConfig,
        klv: &klv::Klv<L>,
    ) -> error::Returns<Self> {
        Ok(Self::sharing(
            game_config,
            &InferLeaves::new(game_config, klv)?,
        ))
    }

    // tables with scratch of their own, reading the lattice and leave table of
    // leaves, which must be of the game config
    pub fn sharing(game_config: &game_config::GameConfig, leaves: &InferLeaves) -> Self {
        Self {
            lat: std::sync::Arc::clone(&leaves.lat),
            leave: std::sync::Arc::clone(&leaves.leave),
            ln_binom: LnBinom::new(game_config.alphabet().num_tiles() as usize),
            sheet: Vec::new(),
            movegen_rack: Vec::new(),
            blank_deltas: Vec::new(),
            pool: Vec::new(),
            placed: Vec::new(),
            avail: Vec::new(),
            racks: Vec::new(),
            ranks: Vec::new(),
            tied: Vec::new(),
            weighed: Vec::new(),
            kept: Vec::new(),
            tiles: Vec::new(),
            weigh: WeighScratch::new(),
            ways: Vec::new(),
            keeps: KeepScratch::default(),
            held: HeldScratch::default(),
            carry: CarryScratch::default(),
            replies: Vec::new(),
            reply_sums: Vec::new(),
            memory: None,
        }
    }

    // the tables that M's inferences read: new's, or, where M infers by rack,
    // no leave table
    pub fn of<M: movegen::Moves, L: kwg::Node>(
        game_config: &game_config::GameConfig,
        klv: &klv::Klv<L>,
        memory: Option<endgame::MemoryLimit>,
    ) -> error::Returns<Self> {
        let mut tables = if M::infers_by_rack() {
            let lat = census::MultisetLattice::new(
                game_config.alphabet().len() as usize,
                game_config.rack_size() as usize,
            )?;
            Self::sharing(
                game_config,
                &InferLeaves {
                    lat: lat.into(),
                    leave: Vec::new().into(),
                },
            )
        } else {
            Self::new(game_config, klv)?
        };
        tables.memory = memory;
        Ok(tables)
    }

    // of's, with every leave worth 0 till fill_leaves fills them in from the
    // walk given here; none where M reads no such table
    pub fn unfilled<M: movegen::Moves>(
        game_config: &game_config::GameConfig,
    ) -> error::Returns<(Self, Option<klv::TallyLeaves>)> {
        let lat = census::MultisetLattice::new(
            game_config.alphabet().len() as usize,
            game_config.rack_size() as usize,
        )?;
        let (leave, walk) = if M::infers_by_rack() {
            (Vec::new(), None)
        } else {
            let walk = klv::TallyLeaves::begin(lat.num_letters());
            (lat.dense(0i32)?, Some(walk))
        };
        let leaves = InferLeaves {
            lat: lat.into(),
            leave: leave.into(),
        };
        Ok((Self::sharing(game_config, &leaves), walk))
    }

    // the leaves' worths, going on from walk till told to pause: whether they
    // are all filled in
    pub fn fill_leaves<L: kwg::Node>(
        &mut self,
        klv: &klv::Klv<L>,
        walk: &mut klv::TallyLeaves,
        pause: Option<Pause<'_>>,
    ) -> bool {
        let lat = &self.lat;
        let leave = std::sync::Arc::make_mut(&mut self.leave);
        while !klv.tally_leaves_from(walk, PAUSE_AFTER, |tally, value| {
            let rank = lat.rank_in_lattice(tally);
            if rank != !0 {
                leave[rank as usize] = value;
            }
        }) {
            if pause.is_some_and(|pause| pause()) {
                return false;
            }
        }
        true
    }
}

// whether the racks are valued by generating each, else by the census sheet,
// as an inference and a draw's value choose: generated while the racks times
// the racks (where plays are found by sets of tiles, with the anagram tables
// or jumbled, times the sets a rack holds if fewer) are no more than the sets
// of up to a rack's tiles the pool holds, and always on a board that leaves no
// bag, whose plays keep what the leaves do not say
#[inline]
fn generates_each_rack<N: kwg::Node>(
    game_config: &game_config::GameConfig,
    vocab: &movegen::Vocab<N>,
    board_tiles: &[u8],
    num_racks: usize,
    pool: impl Iterator<Item = u8>,
    ways: &mut Vec<usize>,
) -> bool {
    if bag_size(board_tiles, game_config) <= 0 {
        return true;
    }
    let rack_size = u32::from(game_config.rack_size());
    count_tallies_up_to(pool, rack_size as usize, ways);
    let sets = ways
        .iter()
        .fold(0usize, |sets, &count| sets.saturating_add(count));
    let jumbled = match game_config.game_rules() {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
    };
    let each = if jumbled || vocab.anagrams().is_some() {
        (1usize.checked_shl(rack_size)).map_or(num_racks, |sets| num_racks.min(sets))
    } else {
        num_racks
    };
    num_racks.saturating_mul(each) <= sets
}

// a rack's best play's equity, as move generation's first values it (a pass
// only when it has no other play), in points; its tiles written in rack_tiles.
// None where its plays, made in parts, are told to pause
#[inline]
fn best_generated<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    tally: &[u8],
    rack_tiles: &mut Vec<u8>,
    part: Option<(&mut movegen::GenPart, Pause<'_>)>,
) -> error::Returns<Option<f64>> {
    rack_tiles.clear();
    for (tile, &count) in (0u8..).zip(tally) {
        rack_tiles.extend(std::iter::repeat_n(tile, usize::from(count)));
    }
    let params = movegen::GenMovesParams {
        board_snapshot,
        rack: rack_tiles,
        max_gen: 1,
        num_exchanges_by_this_player: 0,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    };
    let done = match part {
        Some(part) => move_generator.gen_best_part(&params, movegen::ANYWHERE, part)?,
        None => {
            move_generator.gen_best::<true, _, _>(&params, None)?;
            true
        }
    };
    let value = move_generator.plays().first().map_or(0.0, |best| {
        f64::from(best.equity.raw()) / f64::from(equity::SCALE)
    });
    Ok(done.then_some(value))
}

// how many tiles a draw to kept takes: as many as fill the rack, or as many as
// the bag holds
#[inline]
pub fn draw_size(
    game_config: &game_config::GameConfig,
    kept: &[u8],
    bag: &[u8],
) -> error::Returns<u8> {
    let held = kept.iter().map(|&count| usize::from(count)).sum::<usize>();
    let unseen = bag.iter().map(|&count| usize::from(count)).sum::<usize>();
    let room = usize::from(game_config.rack_size()).saturating_sub(held);
    Ok(u8::try_from(room.min(unseen))?)
}

// every draw to kept from bag prepared in room (DrawValueRoom::prepare_by), as
// many tiles as draw_size says, each rack valued by its best play's equity on
// the board, in points, as move generation's first play values it (a pass, its
// leave, only when it has no other play): each rack generated, or the census
// sheet built once over the tiles the racks come from and each rack read from
// it, as an inference chooses; in the tables' rooms
#[inline]
pub fn draw_value_best<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    room: &mut simmer::DrawValueRoom,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (kept, bag): (&[u8], &[u8]),
) -> error::Returns<()> {
    let k = draw_size(board_snapshot.game_config, kept, bag)?;
    let generate = M::infers_by_rack()
        || draw_value_generates(
            board_snapshot.game_config,
            board_snapshot.vocab,
            board_snapshot.board_tiles,
            (kept, bag, k),
            &mut tables.weigh.ways,
        );
    draw_value_valued(
        tables,
        room,
        move_generator,
        board_snapshot,
        (kept, bag),
        generate,
    )
}

// whether draw_value_best values the draws of k tiles from bag to kept by
// generating each rack, as an inference chooses (else by the census sheet),
// counting them in ways
#[inline]
pub fn draw_value_generates<N: kwg::Node>(
    game_config: &game_config::GameConfig,
    vocab: &movegen::Vocab<N>,
    board_tiles: &[u8],
    (kept, bag, k): (&[u8], &[u8], u8),
    ways: &mut Vec<usize>,
) -> bool {
    let num_racks = count_tallies_of_size_in(bag, usize::from(k), ways);
    let pool = kept.iter().zip(bag).map(|(&kept, &bag)| kept + bag);
    generates_each_rack(game_config, vocab, board_tiles, num_racks, pool, ways)
}

// draw_value_best with each rack generated, its tiles written in a rack the
// caller keeps (for rules no census sheet is made for)
#[inline]
pub fn draw_value_generated<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    (room, rack_tiles): (&mut simmer::DrawValueRoom, &mut Vec<u8>),
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (kept, bag): (&[u8], &[u8]),
) -> error::Returns<()> {
    let at = &mut simmer::Drawing::begin();
    let rooms = (room, rack_tiles);
    draw_value_generated_on(rooms, move_generator, board_snapshot, (kept, bag), at, None)?;
    Ok(())
}

// draw_value_generated, going on from where at is till told to pause: whether
// it is done
#[inline]
pub fn draw_value_generated_on<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    (room, rack_tiles): (&mut simmer::DrawValueRoom, &mut Vec<u8>),
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (kept, bag): (&[u8], &[u8]),
    at: &mut simmer::Drawing,
    pause: Option<Pause<'_>>,
) -> error::Returns<bool> {
    let k = draw_size(board_snapshot.game_config, kept, bag)?;
    let mut part = std::mem::take(&mut at.generating);
    let done = room.prepare_on(
        (kept, bag, k),
        at,
        |tally| {
            let part = pause.map(|pause| (&mut part, pause));
            best_generated(move_generator, board_snapshot, tally, rack_tiles, part)
        },
        &|_| pause.is_some_and(|pause| pause()),
    );
    at.generating = part;
    done
}

// how far draw_value_listed_on is: the census sheet, then the draws read from
// it
pub struct Listing {
    sheet: SheetPart,
    listed: bool,
    drawing: simmer::Drawing,
}

impl Listing {
    pub fn begin() -> Self {
        Self {
            sheet: SheetPart::default(),
            listed: false,
            drawing: simmer::Drawing::begin(),
        }
    }

    // the share of the board's plays listed
    pub fn walked(&self) -> f64 {
        match self.listed {
            true => 1.0,
            false => self.sheet.walked(),
        }
    }
}

// draw_value_best by the census sheet, going on from where at is till told to
// pause: whether it is done
#[inline]
pub fn draw_value_listed_on<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    room: &mut simmer::DrawValueRoom,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (kept, bag): (&[u8], &[u8]),
    at: &mut Listing,
    pause: Option<Pause<'_>>,
) -> error::Returns<bool> {
    let board_tiles = board_snapshot.board_tiles;
    let game_config = board_snapshot.game_config;
    let InferTables {
        lat,
        leave,
        sheet,
        movegen_rack,
        blank_deltas,
        pool,
        ..
    } = tables;
    if !at.listed {
        pool.clear();
        pool.extend(kept.iter().zip(bag).map(|(&k, &b)| k + b));
        let can_exchange = game_config.bag_allows_exchange(bag_size(board_tiles, game_config));
        let listed = infer_sheet_part(
            move_generator,
            board_tiles,
            SpellTables {
                game_config,
                graphs: board_snapshot.vocab,
                klv: board_snapshot.klv,
                lat,
            },
            (pool, can_exchange),
            (movegen_rack, blank_deltas),
            (sheet, pause.map(|pause| (&mut at.sheet, pause))),
        )?;
        if !listed {
            return Ok(false);
        }
        at.listed = true;
    }
    let k = draw_size(game_config, kept, bag)?;
    let (lat, sheet, leave) = (&**lat, &sheet[..], &leave[..]);
    room.prepare_on(
        (kept, bag, k),
        &mut at.drawing,
        |tally| {
            // with no play and no exchange a rack must pass, keeping every
            // tile
            let best = census::best_equity_of(lat, sheet, leave, tally).raw();
            let best = if best < i32::MIN / 8 {
                leave[lat.rank(tally)? as usize]
            } else {
                best
            };
            Ok(Some(f64::from(best) / f64::from(equity::SCALE)))
        },
        &|done| paused_after(done, pause),
    )
}

// draw_value_best, each rack generated, else read from the census sheet
#[inline]
fn draw_value_valued<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    room: &mut simmer::DrawValueRoom,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (kept, bag): (&[u8], &[u8]),
    generate: bool,
) -> error::Returns<()> {
    if generate {
        return draw_value_generated(
            (room, &mut tables.weigh.rack_tiles),
            move_generator,
            board_snapshot,
            (kept, bag),
        );
    }
    let at = &mut Listing::begin();
    draw_value_listed_on(
        tables,
        room,
        move_generator,
        board_snapshot,
        (kept, bag),
        at,
        None,
    )?;
    Ok(())
}

// leaves with their weights, packed for lists of millions, with no allocation
// for each leave: every leave's tiles one after another, where each one ends,
// the weights in the same order, and their running sums, which a weighted draw
// searches. No weight is below 0, past f64's finite range, or not a number
#[derive(Clone, Default)]
pub struct PackedLeaves {
    tiles: Vec<u8>,
    ends: Vec<u32>,
    weights: Vec<f64>,
    sums: Vec<f64>,
    // the tiles every leave is of, a count each, and the most it holds, where
    // known (say_drawn_from)
    drawn_from: Option<(Vec<u8>, usize)>,
}

// how far normalize_from is: the leaves done, their weights' sum before, and
// the running sum since
#[derive(Default)]
pub struct Normalizing {
    at: usize,
    total: f64,
    sum: f64,
}

impl PackedLeaves {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    // room for this many leaves of these many tiles in all
    #[inline]
    pub fn with_capacity(leaves: usize, tiles: usize) -> Self {
        Self {
            tiles: Vec::with_capacity(tiles),
            ends: Vec::with_capacity(leaves),
            weights: Vec::with_capacity(leaves),
            sums: Vec::with_capacity(leaves),
            drawn_from: None,
        }
    }

    // every leave is of these tiles, a count each, and of at most so many
    pub fn say_drawn_from(&mut self, tiles: Vec<u8>, most: usize) {
        self.drawn_from = Some((tiles, most));
    }

    #[inline(always)]
    pub fn are_drawn_from(&self, tiles: &[u8], most: usize) -> bool {
        (self.drawn_from.as_ref()).is_some_and(|(of, held)| of == tiles && *held == most)
    }

    // room for this many more leaves of these many more tiles in all, or the
    // allocator's refusal
    #[inline]
    pub fn try_reserve(
        &mut self,
        leaves: usize,
        tiles: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.tiles.try_reserve_exact(tiles)?;
        self.ends.try_reserve_exact(leaves)?;
        self.weights.try_reserve_exact(leaves)?;
        self.sums.try_reserve_exact(leaves)
    }

    fn room_in(
        &mut self,
        memory: Option<&endgame::MemoryLimit>,
        leaves: usize,
        tiles: usize,
    ) -> Result<(), endgame::Refused> {
        endgame::room_in(memory, &mut self.tiles, tiles)?;
        endgame::room_in(memory, &mut self.ends, leaves)?;
        endgame::room_in(memory, &mut self.weights, leaves)?;
        endgame::room_in(memory, &mut self.sums, leaves)
    }

    // no leaves, the memory kept
    #[inline]
    pub fn clear(&mut self) {
        self.tiles.clear();
        self.ends.clear();
        self.weights.clear();
        self.sums.clear();
        self.drawn_from = None;
    }

    // a leave and its weight after the others; refused for a weight below 0,
    // not finite, or not a number, or past u32's count of tiles in all
    #[inline]
    pub fn push(&mut self, tiles: &[u8], weight: f64) -> error::Returns<()> {
        if !(weight >= 0.0 && weight.is_finite()) {
            return_error!("a leave's weight must be finite and 0 or more".into());
        }
        let end = u32::try_from(self.tiles.len() + tiles.len())
            .map_err(|_| "more tiles than a packed list of leaves can count")?;
        let sum = self.total() + weight;
        if !sum.is_finite() {
            return_error!("the leaves' weights must sum to a finite total".into());
        }
        self.tiles.extend_from_slice(tiles);
        self.ends.push(end);
        self.weights.push(weight);
        self.sums.push(sum);
        Ok(())
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    // the leave at i, in the order pushed
    #[inline(always)]
    pub fn leave(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.tiles[start..self.ends[i] as usize]
    }

    #[inline(always)]
    pub fn weight(&self, i: usize) -> f64 {
        self.weights[i]
    }

    // the leaves at these places, each with its weight
    #[inline(always)]
    pub(crate) fn leaves_in(
        &self,
        at: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (&[u8], f64)> {
        let mut start = match at.start {
            0 => 0,
            first => self.ends[first - 1] as usize,
        };
        (self.ends[at.clone()].iter().zip(&self.weights[at])).map(move |(&end, &weight)| {
            let leave = &self.tiles[start..end as usize];
            start = end as usize;
            (leave, weight)
        })
    }

    // every leave's tiles, one leave after another, and the weights in the
    // same order
    #[inline(always)]
    pub(crate) fn packed(&self) -> (&[u8], &[f64]) {
        (&self.tiles, &self.weights)
    }

    // the weights made to sum to 1, each divided by their sum taken in order,
    // and their running sums with them; none changed while they sum to 0
    #[inline]
    pub fn normalize(&mut self) {
        self.normalize_from(&mut Normalizing::default(), None);
    }

    // normalize, from where it is till told to pause: whether it is done
    #[inline(never)]
    pub fn normalize_from(&mut self, from: &mut Normalizing, pause: Option<Pause<'_>>) -> bool {
        if from.at == 0 {
            from.total = self.total();
        }
        if from.total > 0.0 {
            while let (Some(weight), Some(running)) =
                (self.weights.get_mut(from.at), self.sums.get_mut(from.at))
            {
                *weight /= from.total;
                from.sum += *weight;
                *running = from.sum;
                from.at += 1;
                if paused_after(from.at, pause) {
                    return false;
                }
            }
        }
        true
    }

    // the weights' sum, as the running sums end
    #[inline(always)]
    pub fn total(&self) -> f64 {
        self.sums.last().copied().unwrap_or(0.0)
    }

    // the leave a weighted draw at this point (from 0 up to the total) picks:
    // the first whose running sum passes it, so never a leave of weight 0; no
    // tiles from a list of none
    #[inline]
    pub fn pick(&self, at: f64) -> &[u8] {
        let sums = &self.sums;
        if sums.is_empty() {
            return &[];
        }
        self.leave(sums.partition_point(|&sum| sum <= at).min(sums.len() - 1))
    }
}

// what the watcher knew of the mover's rack before its move: nothing, so that
// it is any rack the unseen tiles could make, what the inference of the
// mover's last move carried, with the tiles the watcher has put back in the
// bag since (those it exchanged), or tiles that it held
#[derive(Clone)]
pub enum Held<'a> {
    Any,
    Kept(&'a Carried, &'a [u8]),
    Known(&'a [u8]),
}

// what the inference of a move carries to the mover's next: the tiles unseen
// just after the move, as a tally, and a weight for each set of size tiles, by
// its place among those sets, the weights summing to 1, a rack's chance then
// being, over each set it holds, its weight times the chance the rest is drawn
// from the pool less it. A placement or a pass carries the leaves the mover
// may have kept; an exchange, each rack the mover may hold after its draw,
// which came from a bag without the tiles thrown back. Nothing is carried
// where nothing was weighed
#[derive(Clone, Default)]
pub struct Carried {
    pool: Vec<u8>,
    size: usize,
    weights: std::sync::Arc<Vec<f64>>, // a sim's to share, not copy
}

impl Carried {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.pool.clear();
        self.size = 0;
        self.fresh_weights();
    }

    // what a placement or a pass carried, made again from its leaves (their
    // weights summing to 1) and the tiles unseen after it, as a tally; refused
    // where there is no room for a weight for each set of so many tiles
    pub fn of_leaves(
        tables: &InferTables,
        leaves: &PackedLeaves,
        pool: &[u8],
    ) -> error::Returns<Self> {
        let mut carried = Self::default();
        carried.go_on_from_leaves(tables, (leaves, pool), &mut 0, None)?;
        Ok(carried)
    }

    // of_leaves into this carry, empty at the first, from the leave at on till
    // told to pause: whether it has them all
    pub fn go_on_from_leaves(
        &mut self,
        tables: &InferTables,
        (leaves, pool): (&PackedLeaves, &[u8]),
        at: &mut usize,
        pause: Option<Pause<'_>>,
    ) -> error::Returns<bool> {
        if leaves.is_empty() {
            return Ok(true);
        }
        let size = leaves.leave(0).len();
        let lat = &tables.lat;
        if size > lat.rack_size() || pool.len() != lat.num_letters() {
            return_error!("the leaves carried on are of other rules".into());
        }
        let start = lat.size_start(size);
        let sets = lat.size_start(size + 1) - start;
        if self.weights.is_empty() {
            let mut weights = Vec::new();
            weights.try_reserve_exact(sets)?;
            weights.resize(sets, 0.0);
            (self.pool, self.size, self.weights) = (pool.to_vec(), size, weights.into());
        }
        let weights = std::sync::Arc::make_mut(&mut self.weights);
        while *at < leaves.len() {
            let rank = lat.rank_bytes(leaves.leave(*at))? as usize;
            let weight = (rank.checked_sub(start)).and_then(|at| weights.get_mut(at));
            *weight.ok_or("the leaves carried on are of more than one size")? = leaves.weight(*at);
            *at += 1;
            if paused_after(*at, pause) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // no weights, kept for writing: this carry's memory, or new memory where a
    // sim still shares the old
    #[inline(always)]
    fn fresh_weights(&mut self) -> &mut Vec<f64> {
        if std::sync::Arc::get_mut(&mut self.weights).is_none() {
            self.weights = std::sync::Arc::default();
        }
        let weights = std::sync::Arc::get_mut(&mut self.weights).unwrap();
        weights.clear();
        weights
    }
}

// after an exchange, the racks its mover may hold now, each with its weight,
// in place of the keeps in leaves, listed (a sim draws them in place instead,
// as ExchangeRacks, which takes no list of millions): the mover drew before
// the tiles it threw back went in, so a keep filled up from the bag, which
// holds them, could be dealt a tile it threw. carried: what
// kept_leaves_carried_into carried of that exchange; where it carried no whole
// racks (no exchange weighed), leaves stays as it was
#[inline]
pub fn exchange_racks_into(
    tables: &mut InferTables,
    carried: &Carried,
    leaves: &mut PackedLeaves,
) -> error::Returns<()> {
    if carried.weights.is_empty() || carried.size != tables.lat.rack_size() {
        return Ok(());
    }
    let InferTables {
        lat,
        kept,
        tiles: rack_tiles,
        ..
    } = tables;
    let start = lat.size_start(carried.size);
    leaves.clear();
    kept.clear();
    kept.resize(carried.pool.len(), 0);
    for (rank, &weight) in (start..).zip(carried.weights.iter()) {
        if weight > 0.0 {
            lat.unrank_in_lattice(rank, kept);
            rack_tiles.clear();
            rack_tiles.extend(
                (0u8..)
                    .zip(kept.iter())
                    .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
            );
            leaves.push(rack_tiles, weight)?;
        }
    }
    Ok(())
}

// after an exchange, the racks its mover may hold now, each with its weight,
// for a sim to deal whole, drawn in place from the weights carried of that
// exchange, shared, not copied: the running sum at the end of each block of
// racks picks the block, a walk of its weights the rack. The sums are those of
// the list exchange_racks_into makes, added in the same order, so a draw at
// any point picks the rack the list's pick does
pub struct ExchangeRacks {
    lat: std::sync::Arc<census::MultisetLattice>,
    start: usize,
    shift: u32,
    pool: bites::Bites,
    weights: std::sync::Arc<Vec<f64>>,
    sums: Box<[f64]>,
}

// racks a block, as a power of 2: 64, the fewest draw time over the sums'
// memory (a full rack's lattice, 4,272,048 racks, takes 534 KB of sums)
const RACKS_SHIFT: u32 = 6;

// a running sum taken over a block of racks
#[inline(always)]
fn add_block(mut total: f64, block: &[f64]) -> f64 {
    for &weight in block {
        if weight > 0.0 {
            total += weight;
        }
    }
    total
}

// an ExchangeRacks::from_weights under way: its lattice, the weights taken so
// far and their running sums
pub struct Weighing {
    lat: std::sync::Arc<census::MultisetLattice>,
    pool: Vec<u8>,
    weights: Vec<f64>,
    sums: Vec<f64>,
    total: f64,
}

impl Weighing {
    // for this many weights; refused where that is not the count of every rack
    // of rack_size over pool's letters
    pub fn begin(pool: &[u8], rack_size: usize, count: usize) -> error::Returns<Self> {
        let lat = census::MultisetLattice::new(pool.len(), rack_size)?;
        let want = lat.size_start(rack_size + 1) - lat.size_start(rack_size);
        if count != want {
            return_error!(format!(
                "an exchange's racks: {count} {}, not {want}",
                crate::text::plural(&count, "weight", "weights")
            ));
        }
        let mut weights = Vec::new();
        weights.try_reserve_exact(count)?;
        let mut sums = Vec::new();
        sums.try_reserve_exact(count.div_ceil(1 << RACKS_SHIFT))?;
        Ok(Self {
            lat: lat.into(),
            pool: pool.to_vec(),
            weights,
            sums,
            total: 0.0,
        })
    }

    // the next weight; refused where it is not finite or not a number, or
    // where those above 0 sum past f64's finite range
    #[inline(always)]
    pub fn add(&mut self, weight: f64) -> error::Returns<()> {
        if weight > 0.0 {
            self.total += weight;
        }
        if !weight.is_finite() || !self.total.is_finite() {
            return_error!(
                "an exchange's racks: each weight must be finite, and their sum above 0 finite"
                    .into()
            );
        }
        self.weights.push(weight);
        if self.weights.len().is_multiple_of(1 << RACKS_SHIFT) {
            self.sums.push(self.total);
        }
        Ok(())
    }

    pub fn end(mut self) -> ExchangeRacks {
        if !self.weights.len().is_multiple_of(1 << RACKS_SHIFT) {
            self.sums.push(self.total);
        }
        let weights = self.weights.into();
        ExchangeRacks::with_sums(self.lat, &self.pool, weights, RACKS_SHIFT, self.sums)
    }
}

impl ExchangeRacks {
    // what the exchange carried
    pub fn carried(&self) -> Carried {
        Carried {
            pool: self.pool.to_vec(),
            size: self.lat.rack_size(),
            weights: self.weights.clone(),
        }
    }

    // none where the carry is of no whole racks (no exchange weighed)
    #[inline]
    pub fn of(tables: &InferTables, carried: &Carried) -> Option<Self> {
        Self::of_in_blocks(tables, carried, RACKS_SHIFT)
    }

    // of, its sums (none at the first) made on till told to pause: none, or
    // whether they are all made
    #[inline(never)]
    pub fn sum_on(
        tables: &InferTables,
        carried: &Carried,
        sums: &mut Vec<f64>,
        pause: Option<Pause<'_>>,
    ) -> bool {
        if carried.weights.is_empty() || carried.size != tables.lat.rack_size() {
            return true;
        }
        let from = sums.len() << RACKS_SHIFT;
        for block in carried.weights[from.min(carried.weights.len())..].chunks(1 << RACKS_SHIFT) {
            sums.push(add_block(sums.last().copied().unwrap_or(0.0), block));
            if paused_after(sums.len() << RACKS_SHIFT, pause) {
                return false;
            }
        }
        true
    }

    // of, with the sums that sum_on made
    pub fn of_sums(tables: &InferTables, carried: &Carried, sums: Vec<f64>) -> Option<Self> {
        if carried.weights.is_empty() || carried.size != tables.lat.rack_size() {
            return None;
        }
        let weights = carried.weights.clone();
        Some(Self::with_sums(
            tables.lat.clone(),
            &carried.pool,
            weights,
            RACKS_SHIFT,
            sums,
        ))
    }

    fn of_in_blocks(tables: &InferTables, carried: &Carried, shift: u32) -> Option<Self> {
        if carried.weights.is_empty() || carried.size != tables.lat.rack_size() {
            return None;
        }
        Some(Self::with_weights(
            tables.lat.clone(),
            &carried.pool,
            carried.weights.clone(),
            shift,
        ))
    }

    // the racks these weights give out (as weights gives them), drawn up from
    // pool (a count a letter), as infer_export gives them out and infer_import
    // takes them back; a weight of 0 or less weighs nothing (a carry leaves a
    // rack none could hold a rounding's worth either side of 0). Refused where
    // their count is not that of every rack of rack_size over pool's letters,
    // or a weight is not finite or not a number, or those above 0 sum past
    // f64's finite range
    pub fn from_weights(pool: &[u8], rack_size: usize, weights: Vec<f64>) -> error::Returns<Self> {
        let mut weighing = Weighing::begin(pool, rack_size, weights.len())?;
        for weight in weights {
            weighing.add(weight)?;
        }
        Ok(weighing.end())
    }

    fn with_weights(
        lat: std::sync::Arc<census::MultisetLattice>,
        pool: &[u8],
        weights: std::sync::Arc<Vec<f64>>,
        shift: u32,
    ) -> Self {
        let mut total = 0.0;
        let sums = (weights.chunks(1 << shift))
            .map(|block| {
                total = add_block(total, block);
                total
            })
            .collect::<Vec<_>>();
        Self::with_sums(lat, pool, weights, shift, sums)
    }

    fn with_sums(
        lat: std::sync::Arc<census::MultisetLattice>,
        pool: &[u8],
        weights: std::sync::Arc<Vec<f64>>,
        shift: u32,
        mut sums: Vec<f64>,
    ) -> Self {
        // the last block a draw past the total clamps to is the last with a
        // rack of weight above 0, as the list's last rack is
        while sums.len() > 1 && sums[sums.len() - 1] == sums[sums.len() - 2] {
            sums.pop();
        }
        if sums.last() == Some(&0.0) {
            sums.clear();
        }
        Self {
            start: lat.size_start(lat.rack_size()),
            lat,
            shift,
            pool: pool.into(),
            weights,
            sums: sums.into_boxed_slice(),
        }
    }

    // the tiles unseen the racks are drawn up from, a count a letter
    #[inline(always)]
    pub fn pool(&self) -> &[u8] {
        &self.pool
    }

    #[inline(always)]
    pub fn rack_size(&self) -> usize {
        self.lat.rack_size()
    }

    // each rack's weight, every rack of the rack's size in the lattice's rank
    // order
    #[inline(always)]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    // each rack of weight above 0, in weights' order: its place there, its
    // tiles as counts (a count a letter), and its weight
    pub fn each_rack(&self, mut f: impl FnMut(usize, &[u8], f64)) {
        let mut counts = vec![0u8; self.lat.num_letters()];
        for (i, &weight) in self.weights.iter().enumerate() {
            if weight > 0.0 {
                self.lat.unrank_in_lattice(self.start + i, &mut counts);
                f(i, &counts, weight);
            }
        }
    }

    // as each_rack, from the place from on, into counts (a count a letter),
    // while f says go on: the place of the rack it said stop at, none once
    // every rack is given
    pub fn each_rack_from(
        &self,
        from: usize,
        counts: &mut [u8],
        mut f: impl FnMut(usize, &[u8], f64) -> bool,
    ) -> Option<usize> {
        for (i, &weight) in self.weights.iter().enumerate().skip(from) {
            if weight > 0.0 {
                self.lat.unrank_in_lattice(self.start + i, counts);
                if !f(i, counts, weight) {
                    return Some(i);
                }
            }
        }
        None
    }

    // how many racks have weight
    pub fn num_racks(&self) -> usize {
        self.weights.iter().filter(|&&weight| weight > 0.0).count()
    }

    #[inline(always)]
    pub fn total(&self) -> f64 {
        self.sums.last().copied().unwrap_or(0.0)
    }

    #[inline(always)]
    pub fn num_letters(&self) -> usize {
        self.lat.num_letters()
    }

    // into counts (a count a letter), the rack a weighted draw at this point
    // (from 0 up to the total) picks: the first whose running sum passes it,
    // so never a rack of weight 0, and past the total the last; none (all
    // counts 0) where no rack has weight
    pub fn pick_into(&self, at: f64, counts: &mut [u8]) {
        counts.fill(0);
        let sums = &self.sums;
        if sums.is_empty() {
            return;
        }
        let b = (sums.partition_point(|&sum| sum <= at)).min(sums.len() - 1);
        let mut run = if b == 0 { 0.0 } else { sums[b - 1] };
        let first = b << self.shift;
        let block = &self.weights[first..(first + (1 << self.shift)).min(self.weights.len())];
        let mut picked = 0;
        for (i, &weight) in block.iter().enumerate() {
            if weight > 0.0 {
                picked = i;
                run += weight;
                if run > at {
                    break;
                }
            }
        }
        self.lat
            .unrank_in_lattice(self.start + first + picked, counts);
    }
}

// the scratch a carried prior is taken in: what the watcher has drawn since
// the mover's last move, a rack, its letters with their counts, a set's count
// of each, and the terms of the sum
#[derive(Default)]
struct HeldScratch {
    drawn: Vec<u8>,
    rack: Vec<u8>,
    items: Vec<(u8, u8)>,
    kept: Vec<u8>,
    terms: Vec<f64>,
}

// set the scratch up for the racks to be weighed from what was carried: false,
// leaving it unread, where nothing was carried or what is unseen now could not
// have come from the carried pool (the watcher's draws since are that pool
// with the tiles put back, less what is unseen now), so that each rack is
// weighed as any the unseen tiles could make
#[inline]
fn hold((carried, put_back): (&Carried, &[u8]), unseen: &[u8], held: &mut HeldScratch) -> bool {
    if carried.weights.is_empty() || carried.pool.len() != unseen.len() {
        return false;
    }
    held.drawn.clear();
    held.drawn.extend_from_slice(&carried.pool);
    for &tile in put_back {
        match held.drawn.get_mut(tile as usize) {
            Some(count) if *count < u8::MAX => *count += 1,
            _ => return false,
        }
    }
    for (drawn, &now) in held.drawn.iter_mut().zip(unseen) {
        match drawn.checked_sub(now) {
            Some(left) => *drawn = left,
            None => return false,
        }
    }
    held.rack.clear();
    held.rack.resize(unseen.len(), 0);
    true
}

// the log of the chance the mover holds this rack (a tally, the lattice's rank
// of it given): over each carried set of size it holds, its weight times the
// chance the rest was drawn from the carried pool less that set, all times the
// chance the watcher then drew what it drew from what the rack and those draws
// left; minus infinity where none could be
#[inline]
fn held_ln_prior(
    lat: &census::MultisetLattice,
    ln_binom: &LnBinom,
    carried: &Carried,
    held: &mut HeldScratch,
    rank: u32,
) -> f64 {
    let HeldScratch {
        drawn,
        rack,
        items,
        kept,
        terms,
    } = held;
    let (pool, size) = (&carried.pool, carried.size);
    lat.unrank_in_lattice(rank as usize, rack);
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let rack_size: usize = rack.iter().map(|&c| c as usize).sum();
    let drawn_size: usize = drawn.iter().map(|&c| c as usize).sum();
    if rack_size < size || rack_size + drawn_size > pool_size {
        return f64::NEG_INFINITY;
    }
    let mut ln_drawn = -ln_binom.ln_binom(pool_size - rack_size, drawn_size);
    for ((&r, &d), &u) in rack.iter().zip(drawn.iter()).zip(pool.iter()) {
        if r + d > u {
            return f64::NEG_INFINITY;
        }
        if d > 0 {
            ln_drawn += ln_binom.ln_binom((u - r) as usize, d as usize);
        }
    }
    items.clear();
    items.extend(
        (0u8..)
            .zip(rack.iter())
            .filter(|&(_, &count)| count > 0)
            .map(|(letter, &count)| (letter, count)),
    );
    let ln_draws = ln_binom.ln_binom(pool_size - size, rack_size - size);
    let start = lat.size_start(size);
    kept.clear();
    kept.resize(items.len(), 0);
    terms.clear();
    each_sub_tally(items, 0, size, kept, &mut |kept| {
        let weight = carried.weights[lat.rank_sparse_in_lattice(
            size,
            (items.iter().zip(kept))
                .filter(|&(_, &k)| k > 0)
                .map(|(&(letter, _), &k)| (letter, k)),
        ) as usize
            - start];
        if weight <= 0.0 {
            return;
        }
        let ln_drew = (items.iter().zip(kept))
            .map(|(&(letter, r), &k)| {
                ln_binom.ln_binom((pool[letter as usize] - k) as usize, (r - k) as usize)
            })
            .sum::<f64>();
        terms.push(weight.ln() + ln_drew - ln_draws);
    });
    let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    top + terms
        .iter()
        .map(|&term| (term - top).exp())
        .sum::<f64>()
        .ln()
        + ln_drawn
}

// every sub-tally of left tiles of the items (letter, count) from the one at i
// on, to f as the count kept of each item, in the items' order
#[inline]
fn each_sub_tally(
    items: &[(u8, u8)],
    i: usize,
    left: usize,
    kept: &mut [u8],
    f: &mut impl FnMut(&[u8]),
) {
    if i == items.len() {
        if left == 0 {
            f(kept);
        }
        return;
    }
    let rest = items[i + 1..]
        .iter()
        .map(|&(_, c)| c as usize)
        .sum::<usize>();
    for c in left.saturating_sub(rest)..=(items[i].1 as usize).min(left) {
        kept[i] = c as u8;
        each_sub_tally(items, i + 1, left - c, kept, f);
    }
    kept[i] = 0;
}

// every keep of left tiles inside a set of a rack's tiles, from item i of the
// rack's items (letter, count) on, the set given as its count of each item
// with what the counts after each come to, in each_sub_tally's order: f(the
// keep's place by the strides, the ways to pick the rest of the set out of the
// rack less the keep). Made an item at a time, the ways multiplied in the
// items' order, as a product of them all would be
#[inline]
fn each_keep_in(
    (items, set, after): (&[(u8, u8)], &[u8], &[usize]),
    (strides, binoms, ways_of): (&[usize], &[f64], usize),
    i: usize,
    left: usize,
    (place, ways): (usize, f64),
    f: &mut impl FnMut(usize, f64),
) {
    if i == items.len() {
        if left == 0 {
            f(place, ways);
        }
        return;
    }
    let (r, w) = (items[i].1 as usize, set[i] as usize);
    for k in left.saturating_sub(after[i + 1])..=w.min(left) {
        each_keep_in(
            (items, set, after),
            (strides, binoms, ways_of),
            i + 1,
            left - k,
            (
                place + k * strides[i],
                ways * binoms[(r - k) * ways_of + (w - k)],
            ),
            f,
        );
    }
}

// the sets inside a rack (its items) holding its keep (kept, a count an item):
// the keep with each part of the rest added, item by item, each with the ways
// to pick that part out of the rest (each_keep_in's ways for that keep in that
// set, multiplied in the items' order) and the part's count
#[inline]
fn each_part_of_rest(
    (items, kept): (&[(u8, u8)], &[u8]),
    (binoms, ways_of): (&[f64], usize),
    i: usize,
    (ways, more): (f64, usize),
    set: &mut [u8],
    f: &mut impl FnMut(&[u8], f64, usize),
) {
    if i == items.len() {
        f(set, ways, more);
        return;
    }
    let rest = (items[i].1 - kept[i]) as usize;
    for part in 0..=rest {
        set[i] = kept[i] + part as u8;
        each_part_of_rest(
            (items, kept),
            (binoms, ways_of),
            i + 1,
            (ways * binoms[rest * ways_of + part], more + part),
            set,
            f,
        );
    }
}

// the scratch an exchange's carry is made in: the ways to pick a few of a few,
// how many tiles the pool holds from each letter on, and a tally
#[derive(Default)]
struct CarryScratch {
    binoms: Vec<f64>,
    cap: Vec<usize>,
    cur: Vec<u8>,
    ways: Vec<usize>,
}

// InferTables's racks, ranks, and tied; on any but the lean arm, racks alone
type CarriedRacks<'a> = (&'a [(u32, i32, f64)], &'a [u32], &'a [bool]);

// by the counts of a rack's tiles, what each set of more than the keep's tiles
// takes of the rack's weight where every keep ties: size by size, in
// each_sub_tally's order
type TiedSets = crate::fash::MyHashMap<Vec<u8>, Vec<f64>>;

fn tied_sets(
    items: &[(u8, u8)],
    (keep, rack_size): (usize, usize),
    (binoms, ways_of): (&[f64], usize),
) -> Vec<f64> {
    let mut set = vec![0; items.len()];
    let mut keeps = 0u32;
    each_sub_tally(items, 0, keep, &mut set, &mut |_| keeps += 1);
    let strides = vec![0; items.len()];
    let mut after = vec![0; items.len() + 1];
    let mut sets = Vec::new();
    for size in keep + 1..=rack_size {
        each_sub_tally(items, 0, size, &mut set, &mut |set| {
            for i in (0..set.len()).rev() {
                after[i] = after[i + 1] + set[i] as usize;
            }
            let mut sum = 0.0;
            each_keep_in(
                (items, set, &after),
                (&strides, binoms, ways_of),
                0,
                keep,
                (0, 1.0),
                &mut |_, ways| sum += ways,
            );
            let away = (size - keep) % 2 == 1;
            sets.push(if away { -sum } else { sum } / f64::from(keeps));
        });
    }
    sets
}

// what one chunk of an exchange's racks adds to its carry (carry_exchange says
// what): each set's signed sum by its rank, in rank order, each sum's terms
// added in the order of the racks and of each rack's sets; and the sum of the
// chunk's keeps' weights. On the lean arm each rack weighs its best keeps;
// given all_tie, every keep of each, and the sets of the keep's size are left
// to by_keep
#[inline]
fn carry_chunk<const LEAN: bool>(
    lat: &census::MultisetLattice,
    (leave, binoms): (&[i32], &[f64]),
    (racks, ranks, tied): CarriedRacks<'_>,
    (keep, g0, fuzz): (usize, i32, f64),
    mut all_tie: Option<&mut TiedSets>,
    parts: &mut Vec<(u32, f64)>,
    spare: &mut Vec<(u32, f64)>,
) -> f64 {
    let rack_size = lat.rack_size();
    let ways_of = rack_size + 1;
    let mut rack = vec![0u8; lat.num_letters()];
    let (mut items, mut strides, mut by_place) = (Vec::new(), Vec::new(), Vec::new());
    let (mut set, mut after, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    let mut kept_tally = vec![0u8; if LEAN { lat.num_letters() } else { 0 }];
    let mut ties = Vec::new();
    let mut total = 0.0;
    parts.clear();
    for (i, &(first, second, ln_prior)) in racks.iter().enumerate() {
        // the rack's rank and its best (as weights_by_keep takes them), or on
        // the lean arm its keep's rank and its gap (as weights_by_leave does),
        // its own rank beside it
        let rank = if LEAN { ranks[i] } else { first };
        lat.unrank_in_lattice(rank as usize, &mut rack);
        items.clear();
        items.extend(
            (0u8..)
                .zip(rack.iter())
                .filter(|&(_, &count)| count > 0)
                .map(|(letter, &count)| (letter, count)),
        );
        if let Some(sets) = &mut all_tie {
            let weight = ln_prior.exp() * fuzz_ln_weight(second, g0, fuzz).exp();
            total += weight;
            set.clear();
            set.extend(items.iter().map(|&(_, count)| count));
            if !sets.contains_key(&set) {
                let made = tied_sets(&items, (keep, rack_size), (binoms, ways_of));
                sets.insert(set.clone(), made);
            }
            items_of(&rack, &mut items, &mut after);
            let mut shares = sets[&set].iter();
            for size in keep + 1..=rack_size {
                lat.each_set_of((&items, &after), size, &mut |rank| {
                    if let Some(share) = shares.next() {
                        parts.push((rank, weight * share));
                    }
                });
            }
            continue;
        }
        if LEAN && !tied[i] {
            // the rack's one keep: the sets that hold a keep of the rack with
            // any weight are the keep and each part of the rest added to it,
            // so only those are made, each with the ways each_keep_in gives
            // that keep in it (the other keeps weigh nothing), in the same
            // order: the same parts, made without walking the other sets
            lat.unrank_in_lattice(first as usize, &mut kept_tally);
            let weight = ln_prior.exp() * fuzz_ln_weight(second, g0, fuzz).exp();
            total += weight;
            kept.clear();
            kept.extend(items.iter().map(|&(letter, _)| kept_tally[letter as usize]));
            set.clear();
            set.resize(items.len(), 0);
            each_part_of_rest(
                (&items, &kept),
                (binoms, ways_of),
                0,
                (1.0, 0),
                &mut set,
                &mut |set, ways, more| {
                    let sum = weight * ways;
                    if sum != 0.0 {
                        let rank = lat.rank_sparse_in_lattice(
                            keep + more,
                            (items.iter().zip(set))
                                .filter(|&(_, &w)| w > 0)
                                .map(|(&(letter, _), &w)| (letter, w)),
                        );
                        parts.push((rank, if more % 2 == 1 { -sum } else { sum }));
                    }
                },
            );
            continue;
        }
        strides.clear();
        let mut places = 1;
        for &(_, count) in items.iter() {
            strides.push(places);
            places *= count as usize + 1;
        }
        by_place.clear();
        by_place.resize(places, 0.0);
        let place = |counts: &[u8]| -> usize {
            (counts.iter().zip(strides.iter()))
                .map(|(&count, &stride)| count as usize * stride)
                .sum()
        };
        if LEAN {
            census::best_keeps_in_lattice(lat, leave, &rack, keep, &mut ties);
            let ln_prior = ln_share(ln_prior, ties.len());
            let weight = ln_prior.exp() * fuzz_ln_weight(second, g0, fuzz).exp();
            for &rank in &ties {
                lat.unrank_in_lattice(rank as usize, &mut kept_tally);
                kept.clear();
                kept.extend(items.iter().map(|&(letter, _)| kept_tally[letter as usize]));
                by_place[place(&kept)] = weight;
                total += weight;
            }
        } else {
            let prior = ln_prior.exp();
            let best = second;
            kept.clear();
            kept.resize(items.len(), 0);
            each_sub_tally(&items, 0, keep, &mut kept, &mut |kept| {
                let rank = lat.rank_sparse_in_lattice(
                    keep,
                    (items.iter().zip(kept))
                        .filter(|&(_, &k)| k > 0)
                        .map(|(&(letter, _), &k)| (letter, k)),
                );
                let weight = prior * fuzz_ln_weight(best - leave[rank as usize], g0, fuzz).exp();
                by_place[place(kept)] = weight;
                total += weight;
            });
        }
        set.clear();
        set.resize(items.len(), 0);
        for size in keep..=rack_size {
            let away = (size - keep) % 2 == 1;
            each_sub_tally(&items, 0, size, &mut set, &mut |set| {
                after.clear();
                after.resize(set.len() + 1, 0);
                for i in (0..set.len()).rev() {
                    after[i] = after[i + 1] + set[i] as usize;
                }
                let mut sum = 0.0;
                each_keep_in(
                    (&items, set, &after),
                    (&strides, binoms, ways_of),
                    0,
                    keep,
                    (0, 1.0),
                    &mut |place, ways| sum += by_place[place] * ways,
                );
                if sum != 0.0 {
                    let rank = lat.rank_sparse_in_lattice(
                        size,
                        (items.iter().zip(set))
                            .filter(|&(_, &w)| w > 0)
                            .map(|(&(letter, _), &w)| (letter, w)),
                    );
                    parts.push((rank, if away { -sum } else { sum }));
                }
            });
        }
    }
    sort_by_rank(lat, keep, parts, spare);
    parts.dedup_by(|later, earlier| {
        if later.0 == earlier.0 {
            earlier.1 += later.1;
            true
        } else {
            false
        }
    });
    total
}

// the parts in rank order, those of one rank in the order they came
#[inline]
fn sort_by_rank(
    lat: &census::MultisetLattice,
    keep: usize,
    parts: &mut Vec<(u32, f64)>,
    spare: &mut Vec<(u32, f64)>,
) {
    let start = lat.size_start(keep);
    let span = lat.size_start(lat.rack_size() + 1) - start;
    let bits = usize::BITS - span.saturating_sub(1).leading_zeros();
    let low = bits / 2;
    let mut counts = Vec::new();
    for (shift, width) in [(0, low), (low, bits - low)] {
        let mask = (1usize << width) - 1;
        counts.clear();
        counts.resize(1 << width, 0usize);
        for &(rank, _) in parts.iter() {
            counts[((rank as usize - start) >> shift) & mask] += 1;
        }
        let mut at = 0;
        for count in &mut counts {
            let n = *count;
            *count = at;
            at += n;
        }
        spare.resize(parts.len(), (0, 0.0));
        for &part in parts.iter() {
            let next = &mut counts[((part.0 as usize - start) >> shift) & mask];
            spare[*next] = part;
            *next += 1;
        }
        std::mem::swap(parts, spare);
    }
}

// a round's parts (carry_chunk's, in the chunks' order) added into weights,
// whose first is the rank start: on the threads, each a span of the ranks of
// its own, so that every weight takes its values in the parts' order on any
// number of threads
#[inline]
fn add_parts(
    weights: &mut [f64],
    start: usize,
    parts: &[Vec<(u32, f64)>],
    threads: usize,
) -> error::Returns<()> {
    if threads <= 1 || parts.len() <= 1 {
        for part in parts {
            for &(rank, value) in part {
                weights[rank as usize - start] += value;
            }
        }
        return Ok(());
    }
    let span = weights.len().div_ceil(threads);
    let slices = (start..).step_by(span).zip(weights.chunks_mut(span));
    parallelism::fill_all(slices.map(|(lo, slice)| {
        move || {
            let hi = lo + slice.len();
            for part in parts {
                let from = part.partition_point(|&(rank, _)| (rank as usize) < lo);
                let to = part.partition_point(|&(rank, _)| (rank as usize) < hi);
                for &(rank, value) in &part[from..to] {
                    slice[rank as usize - lo] += value;
                }
            }
        }
    }))
}

// how far carry_exchange is
struct CarryAt {
    begun: bool,
    rounds: usize, // of racks, or of leaves, added
    total: f64,
    size: Option<usize>, // of the sets being summed, once the racks are added
    drawn: usize,        // rounds of those sets
}

impl CarryAt {
    fn begin() -> Self {
        Self {
            begun: false,
            rounds: 0,
            total: 0.0,
            size: None,
            drawn: 0,
        }
    }
}

// what an exchange keeping keep tiles carries, from the racks it weighed (as
// weights_by_keep takes them, or on the lean arm as weights_by_leave does,
// each rack's own rank beside it in ranks) and the tiles unseen before it: the
// chance of each rack after the draw, which came before the tiles thrown back
// went in. Each set from the keep's size to the rack's takes, over every rack
// holding it and every keep of that rack inside it, the keep's weight times
// the ways to pick the rest of the set out of the tiles thrown back, taken
// away where that rest is of an odd count, all times the ways to draw up a
// rack from the pool less the set over those to draw the thrown tiles' count
// from the bag; then each set is drawn up to a rack a tile at a time. Given
// each keep's weight in by_keep, every keep of every rack ties. Made on this
// many threads
#[inline]
fn carry_exchange<const LEAN: bool>(
    lat: &census::MultisetLattice,
    (leave, ln_binom, by_keep): (&[i32], &LnBinom, Option<&[f64]>),
    (racks, ranks, tied): CarriedRacks<'_>,
    (keep, g0, fuzz): (usize, i32, f64),
    (pool, threads): (&[u8], usize),
    scratch: &mut CarryScratch,
    (carried, at, pause): (&mut Carried, &mut CarryAt, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let paused = || pause.is_some_and(|pause| pause());
    let threads = if cfg!(target_family = "wasm") {
        1
    } else {
        threads.max(1)
    };
    let CarryScratch {
        binoms,
        cap,
        cur,
        ways,
    } = scratch;
    let rack_size = lat.rack_size();
    let num_letters = lat.num_letters();
    let start = lat.size_start(keep);
    let weights = match std::mem::replace(&mut at.begun, true) {
        false => carried.fresh_weights(),
        true => std::sync::Arc::make_mut(&mut carried.weights),
    };
    let sets = lat.size_start(rack_size + 1) - start;
    if at.rounds == 0 && !grow(weights, sets, 0.0, pause)? {
        return Ok(false);
    }
    if let Some(by_keep) = by_keep
        && at.rounds == 0
    {
        for (weight, kept) in weights.iter_mut().zip(by_keep) {
            *weight += kept;
        }
    }
    let ways_of = rack_size + 1;
    binoms.clear();
    binoms.extend((0..ways_of * ways_of).map(|i| binom(i / ways_of, i % ways_of) as f64));
    let binoms = &binoms[..];
    // the racks in chunks of as many as weigh_racks first spreads over
    // threads, each made into its parts on whichever thread, and the parts
    // added in the chunks' order, so that the carry is the same on any number
    // of threads
    let (mut lists, mut spares, mut sums) = (
        vec![Vec::new(); threads],
        vec![Vec::new(); threads],
        vec![0.0; threads],
    );
    let mut sets = vec![by_keep.map(|_| TiedSets::default()); threads];
    let chunks = (0..racks.len())
        .step_by(WEIGH_ACROSS_THREADS_FROM)
        .map(|lo| {
            let hi = (lo + WEIGH_ACROSS_THREADS_FROM).min(racks.len());
            if LEAN {
                (&racks[lo..hi], &ranks[lo..hi], &tied[lo..hi])
            } else {
                (&racks[lo..hi], &ranks[..0], &tied[..0])
            }
        })
        .collect::<Vec<_>>();
    for round in chunks.chunks(threads).skip(at.rounds) {
        if let [chunk] = round {
            sums[0] = carry_chunk::<LEAN>(
                lat,
                (leave, binoms),
                *chunk,
                (keep, g0, fuzz),
                sets[0].as_mut(),
                &mut lists[0],
                &mut spares[0],
            );
        } else {
            let each = round.iter().zip(lists.iter_mut().zip(spares.iter_mut()));
            let each = each.zip(sums.iter_mut().zip(sets.iter_mut()));
            parallelism::fill_all(each.map(|((&chunk, (list, spare)), (sum, sets))| {
                move || {
                    // the lists grow on this thread's own stack: they lie
                    // side by side, and a push to one would take the cache
                    // line its neighbors' threads push through
                    let (mut taken, mut taken_spare) =
                        (std::mem::take(list), std::mem::take(spare));
                    *sum = carry_chunk::<LEAN>(
                        lat,
                        (leave, binoms),
                        chunk,
                        (keep, g0, fuzz),
                        sets.as_mut(),
                        &mut taken,
                        &mut taken_spare,
                    );
                    (*list, *spare) = (taken, taken_spare);
                }
            }))?;
        }
        add_parts(weights, start, &lists[..round.len()], threads)?;
        for sum in &sums[..round.len()] {
            at.total += sum;
        }
        at.rounds += 1;
        if paused() {
            return Ok(false);
        }
    }
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let ln_bag = ln_binom.ln_binom(pool_size - rack_size, rack_size - keep);
    let undrawn = match at.size {
        None => keep..=rack_size,
        Some(_) => rack_size + 1..=rack_size,
    };
    for size in undrawn {
        let scale =
            (ln_binom.ln_binom(pool_size - size, rack_size - size) - ln_bag).exp() / at.total;
        let (from, to) = (
            lat.size_start(size) - start,
            lat.size_start(size + 1) - start,
        );
        for weight in &mut weights[from..to] {
            *weight *= scale;
        }
    }
    if at.size.is_none() {
        at.size = Some(keep + 1);
        if paused() {
            return Ok(false);
        }
    }
    // what reaches a set of one more tile is its own weight and, over each
    // tile it holds, what reached the set without it times the chance that
    // tile was drawn next; a size's sets on the threads, cut by the counts of
    // their first letters as weigh_racks cuts its racks, each set's sum its
    // own whichever thread makes it. The lattice orders a size's sets by the
    // count of each letter in turn, so the sets of a prefix are a span of
    // ranks, from the one with the rest of the tiles in the last letter to the
    // one with them in the letter after the prefix: each prefix writes its own
    // span in place, from the sizes below it, which are made
    cap.clear();
    cap.resize(num_letters + 1, 0);
    for t in (0..num_letters).rev() {
        cap[t] = cap[t + 1] + pool[t] as usize;
    }
    let cap = &cap[..];
    cur.clear();
    cur.resize(num_letters, 0);
    let mut prefixes: Vec<(Vec<u8>, usize)> = Vec::new();
    for size in at.size.unwrap_or(keep + 1)..=rack_size {
        at.size = Some(size);
        let left = (pool_size - (size - 1)) as f64;
        let mut k = 1;
        loop {
            prefixes.clear();
            let mut add = |prefix: &[u8], rest| prefixes.push((prefix.to_vec(), rest));
            // a size begun by one that paused goes on as that one cut it
            if pause.is_some() || at.drawn != 0 {
                let most = WEIGH_ACROSS_THREADS_FROM * CHUNKS_A_THREAD;
                each_prefix_of_at_most(pool, cap, (size, most), cur, ways, &mut add);
                break;
            }
            each_prefix_of_size(pool, cap, 0, k, size, cur, &mut add);
            if prefixes.len() >= threads * CHUNKS_A_THREAD || k >= num_letters {
                break;
            }
            k += 1;
        }
        let from = lat.size_start(size);
        let (below, above) = weights.split_at_mut(from - start);
        let below = &*below;
        let mut rest_of = &mut above[..lat.size_start(size + 1) - from];
        let mut next = from;
        let mut jobs = Vec::with_capacity(prefixes.len());
        for one in &prefixes {
            let (prefix, rest) = one;
            let k = prefix.len();
            let held = (0u8..)
                .zip(prefix.iter().copied())
                .filter(|&(_, count)| count > 0);
            let first = lat.rank_sparse_in_lattice(size, held.clone()) as usize;
            let last = if *rest > 0 && k < num_letters {
                lat.rank_sparse_in_lattice(size, held.chain([(k as u8, *rest as u8)])) as usize
            } else {
                first
            };
            let (_, tail) = std::mem::take(&mut rest_of).split_at_mut(first - next);
            let (span, tail) = tail.split_at_mut(last + 1 - first);
            rest_of = tail;
            next = last + 1;
            jobs.push((one, first, span));
        }
        let walk = |job: &mut (&(Vec<u8>, usize), usize, &mut [f64])| {
            let ((prefix, rest), first, span) = job;
            let k = prefix.len();
            let mut tally = vec![0u8; num_letters];
            tally[..k].copy_from_slice(prefix);
            let mut items = Vec::new();
            each_tally_of_size(pool, cap, k, *rest, &mut tally, &mut |set| {
                items.clear();
                items.extend(
                    (0u8..)
                        .zip(set)
                        .filter(|&(_, &count)| count > 0)
                        .map(|(letter, &count)| (letter, count)),
                );
                let mut sum = 0.0;
                for (i, &(letter, count)) in items.iter().enumerate() {
                    let without = (items.iter().enumerate())
                        .map(|(j, &(l, c))| (l, if j == i { c - 1 } else { c }))
                        .filter(|&(_, c)| c > 0);
                    sum += below[lat.rank_sparse_in_lattice(size - 1, without) as usize - start]
                        * f64::from(pool[letter as usize] - count + 1);
                }
                span[lat.rank_sparse_in_lattice(size, items.iter().copied()) as usize - *first] +=
                    sum / left;
            });
        };
        for round in jobs.chunks_mut(threads).skip(at.drawn) {
            if let [one] = round {
                walk(one);
            } else {
                let walk = &walk;
                parallelism::fill_all(round.iter_mut().map(|job| move || walk(job)))?;
            }
            at.drawn += 1;
            if paused() {
                return Ok(false);
            }
        }
        at.drawn = 0;
    }
    let full = lat.size_start(rack_size) - start;
    weights.copy_within(full.., 0);
    weights.truncate(weights.len() - full);
    carried.pool.clear();
    carried.pool.extend_from_slice(pool);
    carried.size = rack_size;
    Ok(true)
}

// the leaves the mover could have kept, inferred from their move, each with
// its weight (not normalized). The board is the one before the move, and the
// pool is what the watcher could not see then: the tiles not on that board,
// less the rack the watcher still holds. A rack keeps the tiles it did not
// place: all of them for a pass, and for an exchange (whose size alone is
// seen) every leave of that size it holds, each weighed by what it gives up
// against the rack's best (by the lean arm, those the table values most,
// alike).
// Empty when there is nothing to weigh: the bag is empty before the move, or
// its own draw empties it (the mover then holds every unseen tile, whatever
// they kept), a pass (unless InferOptions' weigh_passes), or no rack from the
// pool could have made the move. The racks are weighed on this many threads.
#[inline]
pub fn kept_leaves<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    play: &movegen::Play,
    fuzz: f64,
    threads: usize,
) -> error::Returns<Vec<(Vec<u8>, f64)>> {
    kept_leaves_impl::<false, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        play,
        fuzz,
        threads,
    )
}

// as kept_leaves, by the lean arm alone, so that a build that runs only that
// arm (the wasm) need not carry the other
#[inline]
pub fn kept_leaves_lean<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    play: &movegen::Play,
    fuzz: f64,
    threads: usize,
) -> error::Returns<Vec<(Vec<u8>, f64)>> {
    kept_leaves_impl::<true, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        play,
        fuzz,
        threads,
    )
}

#[inline(always)]
fn kept_leaves_impl<const LEAN: bool, N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    play: &movegen::Play,
    fuzz: f64,
    threads: usize,
) -> error::Returns<Vec<(Vec<u8>, f64)>> {
    let mut leaves = PackedLeaves::new();
    kept_leaves_packed_impl::<LEAN, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, Held::Any),
        (
            InferOptions {
                fuzz,
                threads,
                weigh_passes: false,
            },
            None,
        ),
        (&mut leaves, None),
    )?;
    Ok((0..leaves.len())
        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
        .collect())
}

pub struct InferOptions {
    pub fuzz: f64,
    pub threads: usize,
    pub weigh_passes: bool, // a pass weighs racks too, not only plain deals
}

// kept_leaves's leaves, packed, into leaves, whose memory is kept: an
// inference allocates nothing once the tables' scratch and the list have
// grown (on one thread)
#[inline]
pub fn kept_leaves_packed_into<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    play: &movegen::Play,
    options: InferOptions,
    leaves: &mut PackedLeaves,
) -> error::Returns<()> {
    kept_leaves_packed_impl::<false, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, Held::Any),
        (options, None),
        (leaves, None),
    )?;
    Ok(())
}

// as kept_leaves_packed_into, each rack weighed from what the watcher knew
// before the move, and where carried is given, what the mover's next inference
// is to start from left in it
#[inline]
pub fn kept_leaves_carried_into<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    options: InferOptions,
    (leaves, carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<()> {
    kept_leaves_packed_impl::<false, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, held),
        (options, None),
        (leaves, carried),
    )?;
    Ok(())
}

// kept_leaves_carried_into, going on from partway and stopping when told to
// pause: whether it is done
pub fn kept_leaves_carried_in_steps<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    (options, partway, pause): (InferOptions, &mut Partway, Pause<'_>),
    (leaves, carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<bool> {
    kept_leaves_packed_impl::<false, _, _, _>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, held),
        (options, Some((partway, pause))),
        (leaves, carried),
    )
}

// as kept_leaves_carried_into, by the lean arm alone (the wasm's): an
// exchange's carry is of its racks each with its one keep, as the lean arm
// weighs them
#[inline]
pub fn kept_leaves_carried_into_lean<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    options: InferOptions,
    (leaves, carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<()> {
    kept_leaves_packed_impl::<true, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, held),
        (options, None),
        (leaves, carried),
    )?;
    Ok(())
}

// kept_leaves_carried_into_lean, going on from partway and stopping when told
// to pause: whether it is done
#[inline]
pub fn kept_leaves_carried_in_steps_lean<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    (options, partway, pause): (InferOptions, &mut Partway, Pause<'_>),
    (leaves, carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<bool> {
    kept_leaves_packed_impl::<true, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, held),
        (options, Some((partway, pause))),
        (leaves, carried),
    )
}

// as kept_leaves_packed_into, by the lean arm alone, as kept_leaves_lean
#[inline]
pub fn kept_leaves_packed_lean<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    play: &movegen::Play,
    options: InferOptions,
) -> error::Returns<PackedLeaves> {
    let mut leaves = PackedLeaves::new();
    kept_leaves_packed_impl::<true, _, _, M>(
        tables,
        move_generator,
        board_snapshot,
        watcher_rack,
        (play, Held::Any),
        (options, None),
        (&mut leaves, None),
    )?;
    Ok(leaves)
}

#[inline]
fn kept_leaves_packed_impl<const LEAN: bool, N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    (
        InferOptions {
            fuzz,
            threads,
            weigh_passes,
        },
        steps,
    ): (InferOptions, Option<(&mut Partway, Pause<'_>)>),
    (leaves, mut carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<bool> {
    if M::infers_by_rack() {
        return kept_leaves_by_rack(
            tables,
            move_generator,
            board_snapshot,
            watcher_rack,
            (play, held),
            (fuzz, weigh_passes, steps),
            (leaves, carried),
        );
    }
    let mut whole = Partway::begin();
    let (partway, pause) = match steps {
        Some((partway, pause)) => (partway, Some(pause)),
        None => (&mut whole, None),
    };
    if partway.stage == Stage::Begin {
        leaves.clear();
        if let Some(carried) = carried.as_deref_mut() {
            carried.clear();
        }
    }
    let game_config = board_snapshot.game_config;
    let board_tiles = board_snapshot.board_tiles;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let fuzz = equity_fuzz(fuzz)?;
    let InferTables {
        lat,
        leave,
        ln_binom,
        sheet,
        movegen_rack,
        blank_deltas,
        pool,
        placed,
        avail,
        racks,
        ranks,
        tied,
        weighed,
        kept,
        tiles: leave_tiles,
        weigh,
        keeps,
        held: held_scratch,
        carry: carry_scratch,
        ..
    } = tables;
    game_config.tiles_off_board_of::<M::Scorer>(board_tiles, pool)?;
    game_config.take_rack(pool, watcher_rack)?;
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    if pool_size <= rack_size {
        return Ok(true);
    }
    let bag = pool_size - rack_size;
    placed.clear();
    placed.resize(num_letters, 0);
    let (exchanged, move_value) =
        move_tiles_and_value(&mut M::Scorer::new(), board_snapshot, play, placed)?;
    if placed.iter().zip(pool.iter()).any(|(&p, &u)| p > u) {
        return_error!("the move places tiles the watcher holds or the board has".into());
    }
    // a move placing as many tiles as the bag holds draws it empty (an
    // exchange leaves the bag as it was)
    if exchanged.is_none() && placed.iter().map(|&c| c as usize).sum::<usize>() >= bag {
        return Ok(true);
    }
    if exchanged.is_some() && !game_config.bag_allows_exchange(bag) {
        return Ok(true);
    }
    // an exchange that was made says that the bag held enough for one,
    // whatever the board leaves: then the sheet, which is told so, values the
    // racks, as the generator goes by the board
    let board_allows = game_config.bag_allows_exchange(bag_size(board_tiles, game_config));
    let can_exchange = exchanged.is_some() || board_allows;
    if exchanged.is_none() && !weigh_passes && placed.iter().all(|&c| c == 0) {
        return Ok(true);
    }
    let tiles = || match exchanged {
        Some(n) => MoveTiles::Exchanged(n),
        None => MoveTiles::Placed(placed),
    };
    // each rack as the walk finds it, with the log of its chance before the
    // move: the leave it kept and its gap, or where every keep of an exchange
    // is weighed (by all but the lean arm), the rack and its best equity, the
    // smallest gap kept apart
    let keep = match exchanged {
        Some(n) if !LEAN => Some(rack_size.saturating_sub(n)),
        _ => None,
    };
    let least_gap = std::cell::Cell::new(partway.g0);
    let mut num_weighed = partway.racks;
    // the lean arm carries an exchange from each rack's own rank too
    let lean_exchange = LEAN && exchanged.is_some();
    let lean_carry = lean_exchange && carried.is_some();
    if partway.stage == Stage::Begin {
        racks.clear();
        ranks.clear();
        tied.clear();
    }
    let num_racks = match exchanged {
        Some(_) => count_tallies_of_size_in(pool, rack_size, &mut weigh.ways),
        None => {
            avail.clear();
            avail.extend(pool.iter().zip(placed.iter()).map(|(&u, &p)| u - p));
            count_tallies_of_size_in(
                avail,
                rack_size - placed.iter().map(|&c| c as usize).sum::<usize>(),
                &mut weigh.ways,
            )
        }
    };
    partway.all = num_racks as u64;
    // those holding what is known are fewer than these
    let fewer = matches!(held, Held::Known(known) if !known.is_empty());
    if partway.stage == Stage::Begin && !fewer {
        racks.try_reserve_exact(num_racks)?;
        if lean_exchange {
            tied.try_reserve_exact(num_racks)?;
        }
        if lean_carry {
            ranks.try_reserve_exact(num_racks)?;
        }
    }
    let mut add = |rank: u32, ln_prior: f64, gap: i32, kept: u32| match keep {
        Some(_) => {
            least_gap.set(least_gap.get().min(gap.max(0)));
            racks.push((rank, gap + leave[kept as usize], ln_prior));
        }
        None => {
            let kept = if lean_exchange {
                least_gap.set(least_gap.get().min(gap.max(0)));
                tied.push(kept == census::TIED);
                if kept == census::TIED { rank } else { kept }
            } else {
                kept
            };
            racks.push((kept, gap, ln_prior));
            if lean_carry {
                ranks.push(rank);
            }
        }
    };
    let carried_from = match held {
        Held::Kept(from, put_back) if hold((from, put_back), pool, held_scratch) => Some(from),
        _ => None,
    };
    let known = match held {
        Held::Known(known) if !known.is_empty() => {
            held_scratch.rack.clear();
            held_scratch.rack.resize(num_letters, 0);
            Some(known)
        }
        _ => None,
    };
    let any_rack = carried_from.is_none() && known.is_none();
    let mut add = |rank: u32, ln_prior: f64, gap: i32, kept: u32| {
        num_weighed += 1;
        if any_rack {
            return add(rank, ln_prior, gap, kept);
        }
        let ln_prior = match (carried_from, known) {
            (Some(from), _) => held_ln_prior(lat, ln_binom, from, held_scratch, rank),
            (None, Some(known)) => {
                lat.unrank_in_lattice(rank as usize, &mut held_scratch.rack);
                match holds(&held_scratch.rack, known) {
                    true => ln_prior,
                    false => f64::NEG_INFINITY,
                }
            }
            (None, None) => ln_prior,
        };
        if ln_prior != f64::NEG_INFINITY {
            add(rank, ln_prior, gap, kept);
        }
    };
    let generates = (exchanged.is_none() || board_allows)
        && generates_each_rack(
            game_config,
            board_snapshot.vocab,
            board_tiles,
            num_racks,
            pool.iter().copied(),
            &mut weigh.ways,
        );
    if generates && matches!(partway.stage, Stage::Begin | Stage::Weigh) {
        let whole = weigh_racks_by_generation::<LEAN, _, _, M>(
            move_generator,
            board_snapshot,
            &InferSheet {
                lat,
                sheet: &[],
                leave,
                ln_binom,
            },
            pool,
            ObservedMove {
                tiles: tiles(),
                value: move_value,
            },
            weigh,
            (
                &mut add,
                pause.map(|pause| (&mut partway.weighed, &mut partway.generating, pause)),
            ),
        )?;
        partway.g0 = least_gap.get();
        partway.stage = if whole { Stage::Keep } else { Stage::Weigh };
        if !whole {
            partway.racks = num_weighed;
            return Ok(false);
        }
    } else if partway.stage == Stage::Begin {
        let filled = infer_sheet_part(
            move_generator,
            board_tiles,
            SpellTables {
                game_config,
                graphs: board_snapshot.vocab,
                klv: board_snapshot.klv,
                lat,
            },
            (pool, can_exchange),
            (movegen_rack, blank_deltas),
            (sheet, pause.map(|pause| (&mut partway.sheet, pause))),
        )?;
        if !filled {
            return Ok(false);
        }
        partway.sheet = SheetPart::default();
        partway.stage = Stage::Weigh;
    }
    if partway.stage == Stage::Weigh {
        let whole = weigh_racks_from::<LEAN>(
            &InferSheet {
                lat,
                sheet,
                leave,
                ln_binom,
            },
            pool,
            (tiles(), move_value),
            threads,
            weigh,
            &mut add,
            pause.map(|pause| (&mut partway.weighed, pause)),
        )?;
        partway.g0 = least_gap.get();
        if !whole {
            partway.racks = num_weighed;
            return Ok(false);
        }
        partway.stage = Stage::Keep;
        if pause.is_some_and(|pause| pause()) {
            partway.racks = num_weighed;
            return Ok(false);
        }
    }
    partway.racks = num_weighed;
    let g0 = least_gap.get();
    if partway.stage == Stage::Keep {
        let from = (&mut partway.kept, pause);
        let whole = match (keep, exchanged) {
            (Some(keep), _) => {
                let by = (keep, g0, fuzz);
                weights_by_keep(lat, leave, racks, by, keeps, weighed, from)?
            }
            (None, Some(n)) => {
                let by = (rack_size.saturating_sub(n), g0, fuzz);
                let from = (&mut partway.made, from.0, &mut partway.summed, pause);
                weights_by_share(lat, leave, (racks, tied), by, keeps, weighed, from)?
            }
            (None, None) => {
                let from = (from.0, &mut partway.rising, pause);
                weights_by_leave(racks, (&mut partway.g0, fuzz), weighed, from)
            }
        };
        if !whole {
            return Ok(false);
        }
        let size = match exchanged {
            Some(n) => rack_size.saturating_sub(n),
            None => rack_size - placed.iter().map(|&c| c as usize).sum::<usize>(),
        };
        leaves.room_in(None, weighed.len(), weighed.len() * size)?;
        partway.stage = Stage::Pack;
        if pause.is_some_and(|pause| pause()) {
            return Ok(false);
        }
    }
    if partway.stage == Stage::Pack {
        kept.clear();
        kept.resize(num_letters, 0);
        for &(rank, _, weight) in &weighed[partway.packed..] {
            lat.unrank_in_lattice(rank as usize, kept);
            leave_tiles.clear();
            leave_tiles.extend(
                (0u8..)
                    .zip(kept.iter())
                    .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
            );
            leaves.push(leave_tiles, weight)?;
            partway.packed += 1;
            if paused_after(partway.packed, pause) {
                return Ok(false);
            }
        }
        partway.stage = Stage::Carry;
        if pause.is_some_and(|pause| pause()) {
            return Ok(false);
        }
    }
    // a placement or a pass carries its leaves on, with the tiles unseen after
    // it, which the mover's draw came from; an exchange, whose draw came
    // before the tiles thrown back went in, carries what carry_exchange makes
    // of its racks (on the lean arm, of each rack's best keeps)
    if let Some(carried) = carried
        && !weighed.is_empty()
    {
        match (exchanged, keep) {
            (None, _) => {
                let at = &mut partway.carry;
                let size = rack_size - placed.iter().map(|&c| c as usize).sum::<usize>();
                if !std::mem::replace(&mut at.begun, true) {
                    at.total = weighed.iter().map(|&(_, _, weight)| weight).sum::<f64>();
                    carried
                        .pool
                        .extend(pool.iter().zip(placed.iter()).map(|(&u, &p)| u - p));
                    carried.size = size;
                }
                let start = lat.size_start(size);
                let weights = std::sync::Arc::make_mut(&mut carried.weights);
                if !grow(weights, lat.size_start(size + 1) - start, 0.0, pause)? {
                    return Ok(false);
                }
                let each = at_a_time(weighed.len(), pause);
                for some in weighed.chunks(each).skip(at.rounds) {
                    for &(rank, _, weight) in some {
                        weights[rank as usize - start] += weight / at.total;
                    }
                    at.rounds += 1;
                    if pause.is_some_and(|pause| pause()) {
                        return Ok(false);
                    }
                }
            }
            (Some(n), Some(keep)) if bag >= n => {
                return carry_exchange::<false>(
                    lat,
                    (leave, ln_binom, None),
                    (racks, &[], &[]),
                    (keep, g0, fuzz),
                    (pool, threads),
                    carry_scratch,
                    (carried, &mut partway.carry, pause),
                );
            }
            (Some(n), None) if LEAN && bag >= n => {
                let keep = rack_size.saturating_sub(n);
                let by_keep = one_worth(lat, leave, keep).map(|_| &keeps.by_keep[..]);
                return carry_exchange::<true>(
                    lat,
                    (leave, ln_binom, by_keep),
                    (racks, ranks, tied),
                    (keep, g0, fuzz),
                    (pool, threads),
                    carry_scratch,
                    (carried, &mut partway.carry, pause),
                );
            }
            _ => {}
        }
    }
    Ok(true)
}

// whether a rack (a count each tile) holds every one of these tiles
#[inline]
fn holds(rack: &[u8], tiles: &[u8]) -> bool {
    tiles.iter().all(|&tile| {
        let wanted = tiles.iter().filter(|&&other| other == tile).count();
        rack.get(usize::from(tile))
            .is_some_and(|&count| usize::from(count) >= wanted)
    })
}

// size tiles of avail (a count each tile), taken from the last tile on, into
// cur from the tile from on
#[inline]
fn fill_last(avail: &[u8], cur: &mut [u8], from: usize, mut size: usize) {
    for (cur, &count) in cur[from..].iter_mut().zip(&avail[from..]).rev() {
        *cur = size.min(usize::from(count)) as u8;
        size -= usize::from(*cur);
    }
}

// the tally after cur, as each_tally_of_size orders them; false: cur is the
// last
#[inline]
fn next_tally(avail: &[u8], cur: &mut [u8]) -> bool {
    let mut after = 0;
    for tile in (0..cur.len()).rev() {
        if after > 0 && cur[tile] < avail[tile] {
            cur[tile] += 1;
            fill_last(avail, cur, tile + 1, after - 1);
            return true;
        }
        after += usize::from(cur[tile]);
    }
    false
}

// whether each_weighed_rack weighs a pass, and goes on from the rack that it
// stopped at; and where its next rack's plays are made in parts, told when to
// pause
type EachRack<'a> = (bool, bool, Option<(&'a mut movegen::GenPart, Pause<'a>)>);

// a rack that could have made the move, as each_weighed_rack gives it: its
// count of each tile; the ways to deal it from the tiles unseen; what it gives
// up by the move against its best; and the ranks of the leaves it kept, more
// than one where an exchange could keep several worth the most
pub struct WeighedRack<'a> {
    pub rack: &'a [u8],
    pub chance: f64,
    pub gap: i32,
    pub kept: &'a [u32],
}

// every rack that could have made the move, each one's best move generated, to
// f, which says whether to go on; resumed, from the rack after the one it
// stopped at. Whether every rack was given; none is where the move tells
// nothing: the bag is empty, or the move's draw empties it, or it is a pass
// (unless weigh_passes) or an exchange the bag is too small for
pub fn each_weighed_rack<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    (weigh_passes, resumed, mut parts): EachRack<'_>,
    f: &mut impl FnMut(WeighedRack<'_>) -> error::Returns<bool>,
) -> error::Returns<bool> {
    let game_config = board_snapshot.game_config;
    let board_tiles = board_snapshot.board_tiles;
    let num_letters = usize::from(game_config.alphabet().len());
    let rack_size = usize::from(game_config.rack_size());
    let InferTables {
        lat,
        pool,
        placed,
        avail,
        ranks,
        kept,
        tiles: rack_tiles,
        weigh,
        keeps,
        ..
    } = tables;
    game_config.tiles_off_board_of::<M::Scorer>(board_tiles, pool)?;
    game_config.take_rack(pool, watcher_rack)?;
    let pool_size = pool.iter().map(|&count| usize::from(count)).sum::<usize>();
    if pool_size <= rack_size {
        return Ok(true);
    }
    let bag = pool_size - rack_size;
    placed.clear();
    placed.resize(num_letters, 0);
    let score = || move_generator.score_of(board_snapshot, play);
    let (exchanged, move_value) =
        move_tiles_and_value_by::<M::Scorer, _, _>(score, board_snapshot, play, placed)?;
    if placed.iter().zip(pool.iter()).any(|(&p, &u)| p > u) {
        return_error!("the move places tiles the watcher holds or the board has".into());
    }
    let num_placed = placed
        .iter()
        .map(|&count| usize::from(count))
        .sum::<usize>();
    let tells = match exchanged {
        Some(_) => game_config.bag_allows_exchange(bag),
        None => num_placed < bag && (num_placed != 0 || weigh_passes),
    };
    if !tells {
        return Ok(true);
    }
    let board_bag = bag_size(board_tiles, game_config);
    let no_bag = board_bag <= 0;
    // an exchange that was made is taken at its word on the bag where the
    // board leaves too few tiles for it
    let told = exchanged
        .filter(|&thrown| !game_config.bag_allows_exchange(board_bag) || board_bag < thrown as i64)
        .map(|_| bag);
    // the tiles every rack holds, then those left to deal it from
    let required = &mut *kept;
    required.clear();
    required.resize(num_letters, 0);
    if let Held::Known(known) = held {
        for &tile in known {
            *(required.get_mut(usize::from(tile))).ok_or("no such tile")? += 1;
        }
    }
    for (need, &placed) in required.iter_mut().zip(placed.iter()) {
        *need = placed.max(*need);
    }
    let num_required = required
        .iter()
        .map(|&count| usize::from(count))
        .sum::<usize>();
    if num_required > rack_size || required.iter().zip(pool.iter()).any(|(&r, &u)| r > u) {
        return Ok(true);
    }
    avail.clear();
    avail.extend(pool.iter().zip(required.iter()).map(|(&u, &r)| u - r));
    let WeighScratch { cap, cur, rack, .. } = weigh;
    if !resumed {
        cur.clear();
        cur.resize(num_letters, 0);
        fill_last(avail, cur, 0, rack_size - num_required);
    }
    rack.clear();
    rack.resize(num_letters, 0);
    cap.clear();
    cap.resize(num_letters + 1, 0);
    loop {
        rack_tiles.clear();
        for (tile, (held, (&drawn, &required))) in
            (0u8..).zip(rack.iter_mut().zip(cur.iter().zip(required.iter())))
        {
            *held = drawn + required;
            rack_tiles.extend(std::iter::repeat_n(tile, usize::from(*held)));
        }
        let params = movegen::GenMovesParams {
            board_snapshot,
            rack: rack_tiles,
            max_gen: 1,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        move_generator.told_of_bag(told);
        let made = match &mut parts {
            Some((part, pause)) => {
                let part = (&mut **part, *pause);
                move_generator.gen_best_part(&params, movegen::ANYWHERE, part)
            }
            None => (move_generator.gen_best::<true, _, _>(&params, None)).map(|()| true),
        };
        move_generator.told_of_bag(None);
        if !made? {
            return Ok(false);
        }
        if move_generator.out_of_memory() {
            return Err(Box::new(endgame::Refused));
        }
        let best = (move_generator.plays().first())
            .ok_or("no move generated")?
            .equity
            .raw();
        let chance = (rack.iter().zip(pool.iter()))
            .map(|(&held, &unseen)| binom(usize::from(unseen), usize::from(held)) as f64)
            .product::<f64>();
        let klv = board_snapshot.klv;
        let KeepScratch { keep, .. } = keeps;
        keep.clear();
        let value = match exchanged {
            None => {
                keep.extend(rack.iter().zip(placed.iter()).map(|(&r, &p)| r - p));
                let worth = match no_bag {
                    true => kept_with_no_bag::<M::Scorer>(game_config, keep, num_placed == 0),
                    false => klv.leave_value_from_tally(keep).raw(),
                };
                let value = move_value + worth;
                ranks.clear();
                ranks.push(lat.rank_in_lattice(keep));
                value
            }
            Some(thrown) => {
                for tile in (0..num_letters).rev() {
                    cap[tile] = cap[tile + 1] + usize::from(rack[tile]);
                }
                keep.resize(num_letters, 0);
                ranks.clear();
                let mut most = i32::MIN;
                let size = rack_size.saturating_sub(thrown);
                each_tally_of_size(rack, cap, 0, size, keep, &mut |leave| {
                    let value = klv.leave_value_from_tally(leave).raw();
                    if value > most {
                        most = value;
                        ranks.clear();
                    }
                    if value == most {
                        ranks.push(lat.rank_in_lattice(leave));
                    }
                });
                most
            }
        };
        let goes_on = f(WeighedRack {
            rack,
            chance,
            gap: (best - value).max(0),
            kept: ranks,
        })?;
        if !next_tally(avail, cur) {
            return Ok(true);
        }
        if !goes_on {
            return Ok(false);
        }
    }
}

// kept_leaves_packed_impl where M infers by rack: an exchange's rack keeps
// those of its leaves worth most, its chance split evenly over them. Nothing
// is carried on, and what was carried is not read
fn kept_leaves_by_rack<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    watcher_rack: &[u8],
    (play, held): (&movegen::Play, Held<'_>),
    (fuzz, weigh_passes, steps): (f64, bool, Option<(&mut Partway, Pause<'_>)>),
    (leaves, carried): (&mut PackedLeaves, Option<&mut Carried>),
) -> error::Returns<bool> {
    let mut whole = Partway::begin();
    let (partway, pause) = match steps {
        Some((partway, pause)) => (partway, Some(pause)),
        None => (&mut whole, None),
    };
    let fuzz = equity_fuzz(fuzz)?;
    let resumed = partway.stage != Stage::Begin;
    let mut racks = std::mem::take(&mut tables.racks);
    if !resumed {
        leaves.clear();
        if let Some(carried) = carried {
            carried.clear();
        }
        // what a stopped inference left
        racks = Vec::new();
        partway.g0 = i32::MAX;
        partway.stage = Stage::Weigh;
    }
    let memory = tables.memory.clone();
    let memory = memory.as_ref();
    if !resumed {
        let known = match held {
            Held::Known(known) => known,
            _ => &[],
        };
        let all = count_racks::<M>(
            board_snapshot.game_config,
            (board_snapshot.board_tiles, watcher_rack),
            (play, known),
            weigh_passes,
        )?;
        endgame::room_in(memory, &mut racks, usize::try_from(all)?)?;
    }
    if partway.stage == Stage::Weigh {
        let (g0, num_weighed) = (&mut partway.g0, &mut partway.racks);
        let rising = &mut partway.rising;
        let parts = pause.map(|pause| (&mut partway.generating, pause));
        let done = each_weighed_rack(
            tables,
            move_generator,
            board_snapshot,
            watcher_rack,
            (play, held),
            (weigh_passes, resumed, parts),
            &mut |weighed| {
                *num_weighed += 1;
                *g0 = (*g0).min(weighed.gap);
                endgame::room_in(memory, &mut racks, weighed.kept.len())?;
                let share = weighed.chance / weighed.kept.len() as f64;
                let last = racks.last().map(|&(leave, ..)| leave);
                *rising = *rising && matches!(weighed.kept, [leave] if last < Some(*leave));
                racks.extend((weighed.kept.iter()).map(|&leave| (leave, weighed.gap, share)));
                Ok(!pause.is_some_and(|pause| pause()))
            },
        )?;
        if !done {
            tables.racks = racks;
            return Ok(false);
        }
        partway.stage = Stage::Keep;
    }
    let InferTables {
        lat,
        kept,
        tiles: rack_tiles,
        racks: put_back,
        ..
    } = tables;
    if partway.stage == Stage::Keep {
        let order = |a: &(u32, i32, f64), b: &(u32, i32, f64)| {
            (a.0.cmp(&b.0))
                .then(a.1.cmp(&b.1))
                .then(a.2.total_cmp(&b.2))
        };
        let sorted = match pause {
            _ if partway.rising => true,
            None => crate::apart(|| {
                racks.sort_unstable_by(order);
                true
            }),
            Some(pause) => {
                crate::apart(|| sort_in_steps(&mut racks, order, (&mut partway.kept, pause)))
            }
        };
        // the leaves among them
        let (at, count) = &mut partway.summed;
        let mut counted = sorted;
        while counted && *at < racks.len() {
            let first = at
                .checked_sub(1)
                .is_none_or(|before| racks[before].0 != racks[*at].0);
            *count += usize::from(first);
            *at += 1;
            counted = !paused_after(*at, pause);
        }
        if !counted {
            *put_back = racks;
            return Ok(false);
        }
        let count = *count;
        leaves.room_in(memory, count, count * lat.rack_size())?;
        partway.stage = Stage::Pack;
    }
    let g0 = partway.g0;
    kept.clear();
    kept.resize(lat.num_letters(), 0);
    let mut asked = partway.packed;
    for racks in racks[asked..].chunk_by(|a, b| a.0 == b.0) {
        if partway.packed >= asked + PAUSE_AFTER {
            asked = partway.packed;
            if pause.is_some_and(|pause| pause()) {
                break;
            }
        }
        partway.packed += racks.len();
        let weight = (racks.chunk_by(|a, b| a.1 == b.1))
            .map(|racks| {
                let chance = (racks[1..].iter()).fold(racks[0].2, |sum, rack| sum + rack.2);
                chance * fuzz_ln_weight(racks[0].1, g0, fuzz).exp()
            })
            .sum::<f64>();
        if weight > 0.0 {
            lat.unrank_in_lattice(racks[0].0 as usize, kept);
            rack_tiles.clear();
            for (tile, &count) in (0u8..).zip(kept.iter()) {
                rack_tiles.extend(std::iter::repeat_n(tile, usize::from(count)));
            }
            leaves.push(rack_tiles, weight)?;
        }
    }
    if partway.packed < racks.len() {
        *put_back = racks;
        return Ok(false);
    }
    partway.stage = Stage::Carry;
    Ok(true)
}

// the opponent's best reply to a move, over every rack they could hold: the
// mean and the variance of its equity, in points, as the census sheet values a
// reply (its score, with the opening's adjustment, and the leave it keeps; an
// exchange only when the bag allows one, a pass only when nothing else is
// legal), and the chance that their rack can play all its tiles
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    pub mean: f64,
    pub variance: f64,
    pub bingo: f64,
}

// a reply's sums over the racks, each rack counted as many times as the pool
// can deal it, in millipoints
#[derive(Default)]
struct ReplySums {
    deals: u64,
    equity: i128,
    squares: i128,
    bingos: u64,
}

impl ReplySums {
    #[inline(always)]
    fn add(&mut self, other: &Self) {
        self.deals += other.deals;
        self.equity += other.equity;
        self.squares += other.squares;
        self.bingos += other.bingos;
    }

    // the reply they sum to, over all deals of the pool
    #[inline(always)]
    fn reply(&self, deals: u64) -> Reply {
        let scale = f64::from(equity::SCALE);
        let n = i128::from(deals);
        Reply {
            mean: self.equity as f64 / deals as f64 / scale,
            variance: match n.checked_mul(self.squares) {
                Some(squares) => (squares - self.equity * self.equity) as f64,
                None => n as f64 * self.squares as f64 - (self.equity as f64).powi(2),
            } / (deals as f64 * deals as f64)
                / (scale * scale),
            bingo: self.bingos as f64 / deals as f64,
        }
    }
}

// whether a u64 counts every deal of k of n tiles
fn counts_deals(n: usize, k: usize) -> bool {
    (0..k)
        .try_fold(1u64, |c, i| {
            Some(c.checked_mul((n - i) as u64)? / (i + 1) as u64)
        })
        .is_some()
}

// a reply to a rack that holds the kept tiles, of a pool with more deals than
// a u64 counts: as reply_sums sums it, in floats
fn reply_in_floats(
    lat: &census::MultisetLattice,
    (sheet, leave): (&[i32], &[i32]),
    ReplyTallies { pool, kept }: ReplyTallies<'_>,
    scratch: &mut WeighScratch,
) -> Reply {
    let left = scratch.begin(pool, &MoveTiles::Placed(kept), lat.rack_size());
    let WeighScratch {
        avail,
        cap,
        cur,
        rack,
        ..
    } = scratch;
    let choose =
        |n: u8, k: u8| (0..k).fold(1.0, |ways, i| ways * f64::from(n - i) / f64::from(i + 1));
    let (mut deals, mut equity, mut squares, mut bingos) = (0.0, 0.0, 0.0, 0.0);
    each_tally_of_size(avail, cap, 0, left, cur, &mut |drawn| {
        for (r, (&d, &k)) in rack.iter_mut().zip(drawn.iter().zip(kept)) {
            *r = d + k;
        }
        let ways = (avail.iter().zip(drawn))
            .map(|(&n, &k)| choose(n, k))
            .product::<f64>();
        let rank = lat.rank_in_lattice(rack) as usize;
        let mut best = census::best_equity_of(lat, sheet, leave, rack).raw();
        if best < i32::MIN / 8 {
            best = leave[rank];
        }
        let best = f64::from(best) / f64::from(equity::SCALE);
        deals += ways;
        equity += ways * best;
        squares += ways * best * best;
        if sheet[rank] > 0 {
            bingos += ways;
        }
    });
    let mean = equity / deals;
    Reply {
        mean,
        variance: squares / deals - mean * mean,
        bingo: bingos / deals,
    }
}

// C(n, k), exactly
#[inline(always)]
fn binom(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    (0..k).fold(1u64, |c, i| c * (n - i) as u64 / (i + 1) as u64)
}

struct ReplyTallies<'a> {
    pool: &'a [u8],
    kept: &'a [u8],
}

// the reply's sums over every full rack that holds the kept tiles (a tally)
// and draws the rest from the pool less them, each rack's best reply as
// best_equity_of gives it (its own leave, a pass, when it has no other); the
// draws walked as weigh_racks walks them, on this many threads when they are
// many
#[inline]
fn reply_sums(
    lat: &census::MultisetLattice,
    sheet: &[i32],
    leave: &[i32],
    ReplyTallies { pool, kept }: ReplyTallies<'_>,
    threads: usize,
    scratch: &mut WeighScratch,
    ways: &mut Vec<u64>,
) -> error::Returns<ReplySums> {
    let threads = if cfg!(target_family = "wasm") {
        1
    } else {
        threads
    };
    let num_letters = lat.num_letters();
    // the tiles left to draw once the kept are held, as for a move that placed
    // them, and how many to draw
    let left = scratch.begin(pool, &MoveTiles::Placed(kept), lat.rack_size());
    let WeighScratch {
        avail,
        cap,
        cur,
        rack,
        ways: counts,
        prefixes,
        lefts,
        lanes,
        ..
    } = scratch;
    let (avail, cap) = (&avail[..], &cap[..]);
    // the ways to draw so many of each letter from what is left of it: letter
    // t's for r drawn at t * (left + 1) + r
    let stride = left + 1;
    ways.clear();
    ways.extend((avail.iter()).flat_map(|&u| (0..=left).map(move |r| binom(u as usize, r))));
    let ways = &ways[..];
    let add_rack = |drawn: &[u8], rack: &mut [u8], sums: &mut ReplySums| {
        for (r, (&d, &k)) in rack.iter_mut().zip(drawn.iter().zip(kept)) {
            *r = d + k;
        }
        let deals = (drawn.iter().zip(ways.chunks_exact(stride)))
            .map(|(&d, ways)| ways[d as usize])
            .product::<u64>();
        let rank = lat.rank_in_lattice(rack) as usize;
        let mut best = census::best_equity_of(lat, sheet, leave, rack).raw();
        if best < i32::MIN / 8 {
            best = leave[rank];
        }
        sums.deals += deals;
        sums.equity += i128::from(deals) * i128::from(best);
        sums.squares += i128::from(deals) * (i128::from(best) * i128::from(best));
        // only a play of every tile is entered for the whole rack, and it
        // scores at least its bonus
        if sheet[rank] > 0 {
            sums.bingos += deals;
        }
    };
    let mut sums = ReplySums::default();
    if threads <= 1 || count_tallies_of_size_in(avail, left, counts) < WEIGH_ACROSS_THREADS_FROM {
        each_tally_of_size(avail, cap, 0, left, cur, &mut |drawn| {
            add_rack(drawn, rack, &mut sums)
        });
        return Ok(sums);
    }
    // the draws in chunks by the counts of their first k letters, as
    // weigh_racks cuts them; the sums are exact, so the threads add theirs in
    // any order
    let mut k = 1;
    loop {
        prefixes.clear();
        lefts.clear();
        cur.clear();
        cur.resize(num_letters, 0);
        each_prefix_of_size(avail, cap, 0, k, left, cur, &mut |prefix, left| {
            prefixes.extend_from_slice(prefix);
            lefts.push(left);
        });
        if lefts.len() >= threads * CHUNKS_A_THREAD || k >= num_letters {
            break;
        }
        k += 1;
    }
    let (prefixes, lefts) = (&prefixes[..], &lefts[..]);
    if lanes.len() < threads {
        lanes.resize_with(threads, WeighLane::new);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (next, add_rack) = (&next, &add_rack);
    parallelism::fill_all(lanes[..threads].iter_mut().map(|lane| {
        move || {
            let WeighLane {
                cur, rack, sums, ..
            } = lane;
            cur.clear();
            cur.resize(num_letters, 0);
            rack.clear();
            rack.resize(num_letters, 0);
            *sums = ReplySums::default();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&left) = lefts.get(i) else {
                    break;
                };
                cur[..k].copy_from_slice(&prefixes[i * k..(i + 1) * k]);
                each_tally_of_size(avail, cap, k, left, cur, &mut |drawn| {
                    add_rack(drawn, rack, sums)
                });
            }
        }
    }))?;
    for lane in &lanes[..threads] {
        sums.add(&lane.sums);
    }
    Ok(sums)
}

// the tables' pool and tiles made what the opponent replies from and the board
// it replies on, and whether it may exchange then: none where there is no bag
// to reply from
fn reply_position<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    mover_rack: &[u8],
    play: &movegen::Play,
) -> error::Returns<Option<bool>> {
    let game_config = board_snapshot.game_config;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let InferTables {
        pool,
        placed: used,
        avail: held,
        tiles: board_tiles,
        ..
    } = tables;
    game_config.tiles_off_board_of::<M::Scorer>(board_snapshot.board_tiles, pool)?;
    game_config.take_rack(pool, mover_rack)?;
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    if pool_size <= rack_size {
        return Ok(None);
    }
    let bag = pool_size - rack_size;
    held.clear();
    held.resize(num_letters, 0);
    for &tile in mover_rack {
        held[tile as usize] += 1;
    }
    used.clear();
    used.resize(num_letters, 0);
    board_tiles.clear();
    board_tiles.extend_from_slice(board_snapshot.board_tiles);
    // the tiles the mover draws after it: as many as it places (an exchange
    // leaves the bag as it was)
    let drawn = match play {
        movegen::Play::Exchange { tiles } => {
            if !tiles.is_empty() && !game_config.bag_allows_exchange(bag) {
                return_error!("the bag is too small to exchange".into());
            }
            for &tile in tiles.iter() {
                *used.get_mut(tile as usize).ok_or("no such tile")? += 1;
            }
            0
        }
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } => {
            let strider = game_config.board_layout().dim().lane(*down, *lane);
            for (&tile, i) in word.iter().zip(*idx..) {
                if tile != 0 {
                    board_tiles[strider.at_in_lane(i)] = tile;
                    *used
                        .get_mut(usize::from(M::Scorer::held_tile(tile)))
                        .ok_or("no such tile")? += 1;
                }
            }
            used.iter().map(|&c| c as usize).sum()
        }
    };
    if used.iter().zip(held.iter()).any(|(&u, &h)| u > h) {
        return_error!("the move uses tiles the mover does not hold".into());
    }
    if drawn >= bag {
        return Ok(None);
    }
    Ok(Some(game_config.bag_allows_exchange(bag - drawn)))
}

// the opponent's reply to a move, the board the one before it and the rack the
// mover's then: the opponent holds a full rack of what the mover could not
// see, and may exchange when the bag the mover draws from still holds enough
// after. Their rack is any full rack of that pool, by its chance to be dealt;
// or, given the leaves their last move kept as kept_leaves weighs them, one of
// those, by its weight, drawn to a full rack from the rest of the pool by the
// draw's chance, as a sim draws it. None when there is no bag to reply from:
// the pool holds no more than a rack, or the mover's draw empties the bag (an
// endgame, the solver's). The racks are weighed on this many threads.
#[inline]
pub fn reply_to<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    mover_rack: &[u8],
    kept: &PackedLeaves,
    play: &movegen::Play,
    threads: usize,
) -> error::Returns<Option<Reply>> {
    let Some(can_exchange) = reply_position::<_, _, M>(tables, board_snapshot, mover_rack, play)?
    else {
        return Ok(None);
    };
    let game_config = board_snapshot.game_config;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let InferTables {
        lat,
        leave,
        sheet,
        movegen_rack,
        blank_deltas,
        pool,
        kept: tally,
        tiles: board_tiles,
        weigh,
        ways,
        replies,
        reply_sums: kept_sums,
        ..
    } = tables;
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    infer_sheet_for(
        move_generator,
        board_tiles,
        SpellTables {
            game_config,
            graphs: board_snapshot.vocab,
            klv: board_snapshot.klv,
            lat,
        },
        pool,
        can_exchange,
        (movegen_rack, blank_deltas),
        sheet,
    )?;
    let (lat, sheet, leave, pool) = (&*lat, &sheet[..], &leave[..], &pool[..]);
    let mut reply_holding = |tally: &[u8]| -> error::Returns<Reply> {
        let n = tally.iter().map(|&c| c as usize).sum::<usize>();
        let sums = reply_sums(
            lat,
            sheet,
            leave,
            ReplyTallies { pool, kept: tally },
            threads,
            weigh,
            ways,
        )?;
        let deals = binom(pool_size - n, rack_size - n);
        if sums.deals != deals {
            return_error!(format!(
                "the racks were dealt {} {}, not the pool's {deals}",
                sums.deals,
                crate::text::plural(&sums.deals, "way", "ways")
            ));
        }
        Ok(sums.reply(deals))
    };
    tally.clear();
    tally.resize(num_letters, 0);
    let counted = counts_deals(pool_size, rack_size);
    if kept.is_empty() {
        if !counted {
            let tallies = ReplyTallies { pool, kept: tally };
            return Ok(Some(reply_in_floats(lat, (sheet, leave), tallies, weigh)));
        }
        return Ok(Some(reply_holding(tally)?));
    }
    for i in 0..kept.len() {
        let tiles = kept.leave(i);
        tally.iter_mut().for_each(|c| *c = 0);
        for &tile in tiles {
            *tally.get_mut(tile as usize).ok_or("no such tile")? += 1;
        }
        if tiles.len() > rack_size || tally.iter().zip(pool).any(|(&k, &u)| k > u) {
            return_error!("a kept leave is not in the pool".into());
        }
    }
    let workers = if cfg!(target_family = "wasm") {
        1
    } else {
        threads.min(kept.len())
    };
    kept_sums.clear();
    let mut replied = Vec::new();
    if !counted {
        for i in 0..kept.len() {
            tally.iter_mut().for_each(|c| *c = 0);
            for &tile in kept.leave(i) {
                tally[tile as usize] += 1;
            }
            let tallies = ReplyTallies { pool, kept: tally };
            replied.push(reply_in_floats(lat, (sheet, leave), tallies, weigh));
        }
    } else if workers > 1 {
        // each leave's sums on whichever thread takes it, each on one thread:
        // the sums are exact, so the replies are the same in any order
        if replies.len() < workers {
            replies.resize_with(workers, ReplyLane::new);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let next = &next;
        parallelism::fill_all(replies[..workers].iter_mut().map(|lane| {
            move || {
                lane.done.clear();
                lane.failed = None;
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= kept.len() {
                        break;
                    }
                    lane.tally.clear();
                    lane.tally.resize(num_letters, 0);
                    for &tile in kept.leave(i) {
                        lane.tally[tile as usize] += 1;
                    }
                    let tallies = ReplyTallies {
                        pool,
                        kept: &lane.tally,
                    };
                    match reply_sums(
                        lat,
                        sheet,
                        leave,
                        tallies,
                        1,
                        &mut lane.weigh,
                        &mut lane.ways,
                    ) {
                        Ok(sums) => lane.done.push((i, sums)),
                        Err(e) => {
                            lane.failed = Some(e);
                            break;
                        }
                    }
                }
            }
        }))?;
        kept_sums.resize_with(kept.len(), ReplySums::default);
        for lane in &mut replies[..workers] {
            if let Some(e) = lane.failed.take() {
                return Err(e);
            }
            for (i, sums) in lane.done.drain(..) {
                kept_sums[i] = sums;
            }
        }
    } else {
        for i in 0..kept.len() {
            tally.iter_mut().for_each(|c| *c = 0);
            for &tile in kept.leave(i) {
                tally[tile as usize] += 1;
            }
            let tallies = ReplyTallies { pool, kept: tally };
            kept_sums.push(reply_sums(
                lat, sheet, leave, tallies, threads, weigh, ways,
            )?);
        }
    }
    for (i, sums) in kept_sums.iter().enumerate() {
        let n = kept.leave(i).len();
        let deals = binom(pool_size - n, rack_size - n);
        if sums.deals != deals {
            return_error!(format!(
                "the racks were dealt {} ways, not the pool's {deals}",
                sums.deals
            ));
        }
        replied.push(sums.reply(deals));
    }
    let (mut weight, mut mean, mut square, mut bingo) = (0.0, 0.0, 0.0, 0.0);
    for (i, reply) in replied.iter().enumerate() {
        let w = kept.weight(i);
        weight += w;
        mean += w * reply.mean;
        square += w * (reply.variance + reply.mean * reply.mean);
        bingo += w * reply.bingo;
    }
    if weight <= 0.0 {
        return_error!("the kept leaves weigh nothing".into());
    }
    let mean = mean / weight;
    Ok(Some(Reply {
        mean,
        variance: square / weight - mean * mean,
        bingo: bingo / weight,
    }))
}

// reply_to, or, where M infers by rack, the reply over the racks the opponent
// could hold if they are no more than this many, else over this many drawn as
// they are dealt; with how many were drawn, none where every rack counted. By
// rack, a reply is worth its score alone, no leave with it, and bingo is the
// chance that a rack's best one takes all of it
pub fn reply_over<N: kwg::Node, L: kwg::Node, M: movegen::Moves, R: rand::Rng + ?Sized>(
    tables: &mut InferTables,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    mover_rack: &[u8],
    kept: &PackedLeaves,
    play: &movegen::Play,
    (threads, racks, rng): (usize, u64, &mut R),
) -> error::Returns<Option<(Reply, Option<u64>)>> {
    use rand::RngExt as _;
    if !M::infers_by_rack() {
        let reply = reply_to(
            tables,
            move_generator,
            board_snapshot,
            mover_rack,
            kept,
            play,
            threads,
        )?;
        return Ok(reply.map(|reply| (reply, None)));
    }
    if reply_position::<_, _, M>(tables, board_snapshot, mover_rack, play)?.is_none() {
        return Ok(None);
    }
    let InferTables {
        pool,
        avail,
        kept: tally,
        tiles: board_tiles,
        movegen_rack: rack,
        weigh,
        ..
    } = tables;
    let rack_size = usize::from(board_snapshot.game_config.rack_size());
    let no_leaves = klv::Klv::<L>::empty()?;
    let board_snapshot = movegen::BoardSnapshot::new(
        board_tiles,
        board_snapshot.game_config,
        board_snapshot.vocab,
        &no_leaves,
    );
    // the pool less a leave, into avail
    let without = |avail: &mut Vec<u8>, leave: &[u8]| -> error::Returns<()> {
        avail.clear();
        avail.extend_from_slice(pool);
        if leave.len() > rack_size {
            return_error!("a kept leave is not in the pool".into());
        }
        for &tile in leave {
            match avail.get_mut(usize::from(tile)) {
                Some(count) if *count > 0 => *count -= 1,
                _ => return_error!("a kept leave is not in the pool".into()),
            }
        }
        Ok(())
    };
    let leaves = kept.len().max(1);
    let leave = |at: usize| match kept.is_empty() {
        true => (&[][..], 1.0),
        false => (kept.leave(at), kept.weight(at)),
    };
    let mut every = 0usize;
    for at in 0..leaves {
        let (leave, _) = leave(at);
        without(avail, leave)?;
        let more = rack_size - leave.len();
        every = every.saturating_add(count_tallies_of_size_in(avail, more, &mut weigh.ways));
    }
    let (mut total, mut mean, mut squares, mut bingos) = (0.0, 0.0, 0.0, 0.0);
    let mut add = |rack: &[u8], weight: f64| -> error::Returns<()> {
        let mut worth = 0.0;
        move_generator.best_by_score(&board_snapshot, rack, |_, _, _, word, score| {
            worth = equity::Equity::new(score).as_f64();
            if word.iter().filter(|&&tile| tile != 0).count() == rack_size {
                bingos += weight;
            }
        });
        if move_generator.out_of_memory() {
            return Err(endgame::Refused.into());
        }
        total += weight;
        mean += weight * worth;
        squares += weight * worth * worth;
        Ok(())
    };
    let exact = u64::try_from(every).is_ok_and(|every| every <= racks);
    if exact {
        for at in 0..leaves {
            let (leave, weight) = leave(at);
            without(avail, leave)?;
            let left = avail.iter().map(|&n| usize::from(n)).sum::<usize>();
            let more = rack_size - leave.len();
            let deals = binom(left, more) as f64;
            tally.clear();
            tally.resize(avail.len(), 0);
            fill_last(avail, tally, 0, more);
            loop {
                rack.clear();
                rack.extend_from_slice(leave);
                for (tile, &count) in (0u8..).zip(tally.iter()) {
                    rack.extend(std::iter::repeat_n(tile, usize::from(count)));
                }
                rack.sort_unstable();
                let ways = (avail.iter().zip(tally.iter()))
                    .map(|(&n, &k)| binom(usize::from(n), usize::from(k)) as f64)
                    .product::<f64>();
                add(rack, weight * ways / deals)?;
                if !next_tally(avail, tally) {
                    break;
                }
            }
        }
    } else {
        for _ in 0..racks {
            rack.clear();
            if !kept.is_empty() {
                rack.extend_from_slice(kept.pick(rng.random::<f64>() * kept.total()));
            }
            without(avail, rack)?;
            crate::inferred::deal_to(rack, rack_size, avail, rng);
            add(rack, 1.0)?;
        }
    }
    if total <= 0.0 {
        return_error!("the kept leaves weigh nothing".into());
    }
    let mean = mean / total;
    Ok(Some((
        Reply {
            mean,
            variance: squares / total - mean * mean,
            bingo: bingos / total,
        },
        (!exact).then_some(racks),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, build};

    // every word of two or three tiles from A, E, and T
    #[inline]
    fn tiny_words() -> Vec<bites::Bites> {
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
        words
    }

    // tiny_words as a graph
    #[inline]
    fn tiny_kwg() -> std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &tiny_words(),
        )
        .unwrap();
        std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap())
    }

    // the leaves a move keeps, seen either on an empty board by a player
    // holding an E, or on a board holding the first tiles in alphabet order,
    // this many, by the player holding the Z: with 79 on it, every tile but
    // the last 21 (3 S, then T to Z), so that only 20 are unseen and the
    // inference is quick
    #[inline]
    fn leaves_after(on_board: usize, play: &movegen::Play, fuzz: f64) -> Vec<(Vec<u8>, f64)> {
        leaves_under(
            &game_config::make_english_game_config(),
            &tiny_kwg(),
            on_board,
            play,
            fuzz,
        )
    }

    // the same, under these rules and words
    #[inline]
    fn leaves_under(
        game_config: &game_config::GameConfig,
        kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
        on_board: usize,
        play: &movegen::Play,
        fuzz: f64,
    ) -> Vec<(Vec<u8>, f64)> {
        let alphabet = game_config.alphabet();
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut board_tiles = vec![0u8; 15 * 15];
        let mut watcher_rack = vec![5];
        if on_board > 0 {
            let mut square = 0;
            for tile in 0..alphabet.len() {
                for _ in 0..alphabet.freq(tile) {
                    if square < on_board {
                        board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                        square += 1;
                    }
                }
            }
            watcher_rack[0] = 26;
        }
        let vocab_view = crate::movegen::Vocab::bare(kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, game_config, &vocab_view, &klv);
        let mut tables = InferTables::new(game_config, &klv).unwrap();
        let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
        let mut leaves = PackedLeaves::new();
        kept_leaves_packed_into(
            &mut tables,
            &mut move_generator,
            &board_snapshot,
            &watcher_rack,
            play,
            InferOptions {
                fuzz,
                threads: 2,
                weigh_passes: true,
            },
            &mut leaves,
        )
        .unwrap();
        (0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect()
    }

    // under jumbled rules, on the alphagrams of tiny_words (every order of
    // each is a word), a move keeps what it keeps under the classic rules
    #[test]
    #[inline]
    fn jumbled_rules_infer_as_classic_ones_on_words_whose_anagrams_are_words() {
        let classic = game_config::make_english_game_config();
        let jumbled = game_config::make_jumbled_english_game_config();
        let bytes = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &build::make_alphagrams(&tiny_words()).unwrap(),
        )
        .unwrap();
        let alphagrams =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap());
        let at = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [1, 20][..].into(),
            score: equity::Equity::new(0),
        };
        for fuzz in [0.0, 3.0] {
            let want = leaves_under(&classic, &tiny_kwg(), 0, &at, fuzz);
            assert!(!want.is_empty());
            assert_eq!(leaves_under(&jumbled, &alphagrams, 0, &at, fuzz), want);
        }
    }

    // a draw's value prepared through the census sheet is its value prepared
    // by each rack's move generation: the same draws, ways, values, and
    // shares, on an empty board (two blanks unseen), a midgame board, and one
    // near the end, under classic rules and under jumbled ones on the
    // alphagrams' graph; each draw asked of a room prepared once answers as
    // the room's mean and deviation, and as its own rack valued alone
    #[test]
    #[inline]
    fn a_draws_value_through_the_sheet_is_its_value_by_each_rack() {
        let klv = klv::kbwg_from_bytes_alloc(klv::make_klv2(&[
            (&[0], 6.0),
            (&[1], 1.5),
            (&[5], 2.0),
            (&[1, 5], 3.0),
            (&[19], 4.0),
            (&[17], -5.0),
        ]))
        .unwrap();
        let alphagrams = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::DawgOnly,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &build::make_alphagrams(&tiny_words()).unwrap(),
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let classic = tiny_kwg();
        let english = game_config::make_english_game_config();
        let jumbled = game_config::make_jumbled_english_game_config();
        let mut midgame = vec![0u8; 15 * 15];
        midgame[7 * 15 + 7..7 * 15 + 10].copy_from_slice(&[1, 20, 5]);
        midgame[8 * 15 + 9] = 0x81;
        for (game_config, kwg) in [(&english, &classic), (&jumbled, &alphagrams)] {
            let mut tables = InferTables::new(game_config, &klv).unwrap();
            let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
            for (board_tiles, kept, drawn) in [
                (
                    vec![0u8; 15 * 15],
                    vec![(1u8, 2u8), (5, 1), (20, 1)],
                    vec![(1u8, 1u8), (19, 1), (0, 1)],
                ),
                (
                    midgame.clone(),
                    vec![(1, 1), (5, 2), (14, 1)],
                    vec![(0, 1), (19, 1), (5, 1)],
                ),
                (
                    board_of(game_config, 70),
                    vec![(19, 2), (20, 1)],
                    vec![(21, 1), (22, 1), (5, 1), (9, 1)],
                ),
            ] {
                let letters = game_config.alphabet().len() as usize;
                let tally = |tiles: &[(u8, u8)]| {
                    let mut tally = vec![0u8; letters];
                    for &(tile, count) in tiles {
                        tally[tile as usize] += count;
                    }
                    tally
                };
                let (kept, wanted) = (tally(&kept), tally(&drawn));
                let mut bag = game_config.tiles_off_board(&board_tiles).unwrap();
                for (unseen, &held) in bag.iter_mut().zip(&kept) {
                    *unseen -= held;
                }
                // the tiles drawn: those wanted the bag holds, the rest of a
                // full draw from its last letters
                let mut left = usize::from(draw_size(game_config, &kept, &bag).unwrap());
                let mut drawn = vec![0u8; letters];
                for at in 0..letters {
                    let take = wanted[at].min(bag[at]).min(left as u8);
                    drawn[at] = take;
                    left -= usize::from(take);
                }
                for at in (0..letters).rev() {
                    let take = (bag[at] - drawn[at]).min(left as u8);
                    drawn[at] += take;
                    left -= usize::from(take);
                }
                assert_eq!(left, 0);
                let vocab = crate::movegen::Vocab::bare(kwg);
                let board_snapshot =
                    movegen::BoardSnapshot::new(&board_tiles, game_config, &vocab, &klv);
                let room = &mut simmer::DrawValueRoom::empty();
                let mut value_by = |generate| {
                    draw_value_valued(
                        &mut tables,
                        room,
                        &mut move_generator,
                        &board_snapshot,
                        (&kept, &bag),
                        generate,
                    )
                    .unwrap();
                    let value = room.of(&drawn).unwrap();
                    // the drawn rack valued alone, as the room valued it
                    let rack = (kept.iter().zip(&drawn))
                        .map(|(&kept, &drawn)| kept + drawn)
                        .collect::<Vec<_>>();
                    let mut tiles = Vec::new();
                    let alone = best_generated(
                        &mut move_generator,
                        &board_snapshot,
                        &rack,
                        &mut tiles,
                        None,
                    )
                    .unwrap()
                    .unwrap();
                    if generate {
                        assert_eq!(value.value, alone, "{kept:?} {drawn:?}");
                    }
                    // every draw asked answers the same mean and deviation
                    let first = room.of(&drawn).unwrap();
                    assert_eq!((first.mean, first.deviation), (value.mean, value.deviation));
                    value
                };
                let by_sheet = value_by(false);
                let by_moves = value_by(true);
                let fields = |v: &crate::simmer::DrawValue| {
                    let numbers = (v.value, v.vs_average, v.below, v.equal, v.mean);
                    (numbers, v.deviation, v.draws, v.ways.clone().count())
                };
                assert_eq!(fields(&by_sheet), fields(&by_moves), "{kept:?} {drawn:?}");
                assert!(by_sheet.draws > 1, "{}", by_sheet.draws);
            }
        }
    }

    // so too the sheet, which jumbled rules build each span's multisets once
    #[test]
    #[inline]
    fn jumbled_rules_build_the_classic_sheet_on_words_whose_anagrams_are_words() {
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let bytes = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &build::make_alphagrams(&tiny_words()).unwrap(),
        )
        .unwrap();
        let alphagrams =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap());
        let classic = std::sync::Arc::new(tiny_kwg());
        let mut board_tiles = vec![0u8; 15 * 15];
        // the empty board, then a midgame one
        for step in 0..2 {
            if step > 0 {
                board_tiles[7 * 15 + 7..7 * 15 + 10].copy_from_slice(&[1, 20, 5]);
                board_tiles[8 * 15 + 9] = 0x81;
            }
            let sheet_under = |game_config: &game_config::GameConfig, kwg| {
                let lat = census::MultisetLattice::new(27, 7).unwrap();
                let pool = game_config.tiles_off_board(&board_tiles).unwrap();
                let mut sheet = Vec::new();
                infer_sheet_for(
                    &mut movegen::KurniaMoveGenerator::new(game_config),
                    &board_tiles,
                    SpellTables {
                        game_config,
                        graphs: &crate::movegen::Vocab::bare(kwg),
                        klv: &klv,
                        lat: &lat,
                    },
                    &pool,
                    true,
                    (&mut Vec::new(), &mut Vec::new()),
                    &mut sheet,
                )
                .unwrap();
                sheet
            };
            let want = sheet_under(&game_config::make_english_game_config(), &classic);
            assert!(want.iter().any(|&v| v > 0));
            assert!(
                sheet_under(
                    &game_config::make_jumbled_english_game_config(),
                    &alphagrams
                ) == want
            );
        }
    }

    #[test]
    #[inline]
    fn an_opening_two_tile_play_keeps_five_and_at_fuzz_0_nothing_that_plays_more() {
        // AT across the center: a rack holding another A, E, or T had a
        // three-tile word worth more (a blank adds nothing to a score), so at
        // fuzz 0 none of those racks weighs anything
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [1, 20][..].into(),
            score: equity::Equity::new(0),
        };
        let leaves = leaves_after(0, &play, 0.0);
        assert!(!leaves.is_empty());
        for (leave, weight) in &leaves {
            assert_eq!(leave.len(), 5);
            assert!(*weight > 0.0);
            assert!(
                leave.iter().all(|&t| ![1, 5, 20].contains(&t)),
                "{leave:?} could have played more"
            );
        }
        // above fuzz 0 those weigh something too
        let leaves = leaves_after(0, &play, 3.0);
        assert!(leaves.iter().any(|(leave, _)| leave.contains(&5)));
    }

    // by default a pass infers nothing at any bag size, so its rack is dealt
    // by plain draw chances; weigh_passes weighs each rack it could have kept
    #[test]
    #[inline]
    fn a_pass_infers_nothing_unless_passes_are_weighed() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut tables = InferTables::new(&game_config, &klv).unwrap();
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        // the empty board under rules whose bag holds only the tiles the tiny
        // lexicon spells and the blanks, so that the racks a pass could have
        // kept are about a hundred, not the millions a whole bag deals
        let small_bag = {
            let mut text = String::new();
            for line in include_str!("alphabets/english.txt").lines() {
                let kept = (line.split_whitespace().next())
                    .is_some_and(|label| ["?", "A", "E", "T"].contains(&label));
                // each field as it is, but the count (the third) of a tile not
                // kept, 0
                for (i, field) in line.split_whitespace().enumerate() {
                    if i > 0 {
                        text.push(' ');
                    }
                    text.push_str(if i == 2 && !kept { "0" } else { field });
                }
                text.push('\n');
            }
            let mut rules = game_config::make_english_game_config();
            let game_config::GameConfig::Static(rules_of) = &mut rules;
            rules_of.alphabet = crate::alphabet::Alphabet::new_static_from_text(&text).unwrap();
            rules
        };
        for (game_config, on_board) in [(&small_bag, 0), (&game_config, 79), (&game_config, 91)] {
            let mut tables = InferTables::new(game_config, &klv).unwrap();
            let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
            let alphabet = game_config.alphabet();
            let mut board_tiles = vec![0u8; 15 * 15];
            let mut square = 0;
            for tile in 0..alphabet.len() {
                for _ in 0..alphabet.freq(tile) {
                    if square < on_board {
                        board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                        square += 1;
                    }
                }
            }
            let watcher_rack = [if on_board > 0 { 26 } else { 5 }];
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let board_snapshot =
                movegen::BoardSnapshot::new(&board_tiles, game_config, &vocab_view, &klv);
            let mut leaves = PackedLeaves::new();
            for weigh_passes in [false, true] {
                kept_leaves_packed_into(
                    &mut tables,
                    &mut move_generator,
                    &board_snapshot,
                    &watcher_rack,
                    &pass,
                    InferOptions {
                        fuzz: FUZZ,
                        threads: 2,
                        weigh_passes,
                    },
                    &mut leaves,
                )
                .unwrap();
                assert_eq!(
                    leaves.is_empty(),
                    !weigh_passes,
                    "{on_board} {weigh_passes}"
                );
            }
            assert!((0..leaves.len()).all(|i| leaves.leave(i).len() == 7));
        }
        let weighed = leaves_after(79, &pass, FUZZ);
        let plain = kept_leaves(
            &mut tables,
            &mut move_generator,
            &movegen::BoardSnapshot::new(
                &[0u8; 15 * 15],
                &game_config,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &[5],
            &pass,
            FUZZ,
            2,
        )
        .unwrap();
        assert!(!weighed.is_empty() && plain.is_empty());
    }

    #[test]
    #[inline]
    fn an_exchange_weighs_each_keep_by_what_it_gives_up() {
        // a rack of AAB keeping one: B is worth 3.105 points more than A
        let lat = census::MultisetLattice::new(3, 3).unwrap();
        let mut leave = vec![0i32; lat.len()];
        leave[lat.rank(&[0, 1, 0]).unwrap() as usize] = 1000;
        leave[lat.rank(&[0, 0, 1]).unwrap() as usize] = 4105;
        let mut keeps = Vec::new();
        each_keep(
            &lat,
            &leave,
            (&[0, 2, 1], &mut Vec::new(), &mut Vec::new()),
            4112,
            1,
            &mut |kept, gap| keeps.push((lat.tally(kept as usize).unwrap(), gap)),
        );
        keeps.sort_unstable();
        assert_eq!(keeps, [(vec![0, 0, 1], 7), (vec![0, 1, 0], 3112)]);
        let mut weighed = Vec::new();
        weights_by_keep(
            &lat,
            &leave,
            &[(lat.rank(&[0, 2, 1]).unwrap(), 4112, 0.0)],
            (1, 7, equity_fuzz(3.105).unwrap()),
            &mut KeepScratch::default(),
            &mut weighed,
            (&mut 0, None),
        )
        .unwrap();
        assert_eq!(weighed.len(), 2);
        let (hi, lo) = (
            weighed[0].2.max(weighed[1].2),
            weighed[0].2.min(weighed[1].2),
        );
        assert!((hi / lo / std::f64::consts::E - 1.0).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn an_exchange_at_fuzz_0_keeps_every_keep_that_ties() {
        // the empty klv values every leave alike, so every 4 of the pool ties
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let mut pool = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        let mut on_board = 79u8;
        for count in pool.iter_mut() {
            let taken = (*count).min(on_board);
            *count -= taken;
            on_board -= taken;
        }
        pool[26] -= 1;
        let exchange = movegen::Play::Exchange {
            tiles: [0u8; 3][..].into(),
        };
        let leaves = leaves_after(79, &exchange, 0.0);
        assert_eq!(leaves.len(), count_tallies_of_size(&pool, 4));
    }

    // summed by keep, an exchange's leaves weigh what a list of every keep of
    // every rack weighs, bit for bit, on threads or one
    #[test]
    #[inline]
    fn an_exchanges_keeps_summed_by_keep_are_its_keeps_listed() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = InferTables::new(&game_config, &klv).unwrap();
        let (lat, leave) = (&tables.lat, &tables.leave);
        let mut board_tiles = vec![0u8; 15 * 15];
        let mut square = 0;
        for tile in 0..game_config.alphabet().len() {
            for _ in 0..game_config.alphabet().freq(tile) {
                if square < 70 {
                    board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                    square += 1;
                }
            }
        }
        let mut pool = game_config.tiles_off_board(&board_tiles).unwrap();
        game_config.take_rack(&mut pool, &[26]).unwrap();
        let ln_binom = LnBinom::new(pool.iter().map(|&c| c as usize).sum());
        let mut sheet = Vec::new();
        infer_sheet_for(
            &mut movegen::KurniaMoveGenerator::new(&game_config),
            &board_tiles,
            SpellTables {
                game_config: &game_config,
                graphs: &crate::movegen::Vocab::bare(&kwg),
                klv: &klv,
                lat,
            },
            &pool,
            true,
            (&mut Vec::new(), &mut Vec::new()),
            &mut sheet,
        )
        .unwrap();
        let is = InferSheet {
            lat,
            sheet: &sheet,
            leave,
            ln_binom: &ln_binom,
        };
        let fuzz = equity_fuzz(FUZZ).unwrap();
        let (mut racks, mut listed) = (Vec::new(), Vec::new());
        weigh_racks(
            &is,
            &pool,
            MoveTiles::Exchanged(3),
            0,
            1,
            &mut WeighScratch::new(),
            &mut |rank, ln_prior, gap, kept| {
                let best = gap + leave[kept as usize];
                racks.push((rank, best, ln_prior));
                each_keep(
                    lat,
                    leave,
                    (
                        &lat.tally(rank as usize).unwrap(),
                        &mut Vec::new(),
                        &mut Vec::new(),
                    ),
                    best,
                    4,
                    &mut |kept, gap| listed.push((kept, gap, ln_prior)),
                );
            },
        )
        .unwrap();
        let mut by_list = Vec::new();
        weights_by_leave(
            &listed,
            (&mut 0, fuzz),
            &mut by_list,
            (&mut 0, &mut true, None),
        );
        let g0 = listed.iter().map(|&(_, gap, _)| gap.max(0)).min().unwrap();
        let mut by_keep = Vec::new();
        weights_by_keep(
            lat,
            leave,
            &racks,
            (4, g0, fuzz),
            &mut KeepScratch::default(),
            &mut by_keep,
            (&mut 0, None),
        )
        .unwrap();
        assert!(by_keep.len() > 1);
        assert_eq!(by_keep.len(), by_list.len());
        for (a, b) in by_keep.iter().zip(&by_list) {
            assert_eq!((a.0, a.2.to_bits()), (b.0, b.2.to_bits()));
        }
        let exchange = movegen::Play::Exchange {
            tiles: [0u8; 3][..].into(),
        };
        let infer_on = |threads| {
            kept_leaves(
                &mut InferTables::new(&game_config, &klv).unwrap(),
                &mut movegen::KurniaMoveGenerator::new(&game_config),
                &movegen::BoardSnapshot::new(
                    &board_tiles,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                &[26],
                &exchange,
                FUZZ,
                threads,
            )
            .unwrap()
        };
        let one = infer_on(1);
        assert_eq!(one.len(), by_list.len());
        for ((tiles, weight), b) in one.iter().zip(&by_list) {
            assert_eq!(lat.rank_bytes(tiles).unwrap(), b.0);
            assert_eq!(weight.to_bits(), b.2.to_bits());
        }
        assert_eq!(infer_on(4), one);
    }

    #[test]
    #[inline]
    fn a_move_that_draws_the_bag_empty_leaves_nothing_to_weigh() {
        // with 91 on the board and the Z watching, 8 are unseen (U, two V, two
        // W, X, two Y), so the bag holds one: a move placing a Y draws it, and
        // the mover then holds every unseen tile, whatever they kept
        let y = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [25][..].into(),
            score: equity::Equity::new(0),
        };
        assert!(leaves_after(91, &y, 3.0).is_empty());
        // a pass leaves the bag as it was, so its leaves are weighed
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        assert!(!leaves_after(91, &pass, 3.0).is_empty());
    }

    // a board holding the first tiles in alphabet order, this many (a blank as
    // an A), and that board with tiles placed
    #[inline]
    fn board_of(game_config: &game_config::GameConfig, on_board: usize) -> Vec<u8> {
        let alphabet = game_config.alphabet();
        let mut board_tiles = vec![0u8; 15 * 15];
        let mut square = 0;
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                if square < on_board {
                    board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                    square += 1;
                }
            }
        }
        board_tiles
    }

    #[inline]
    fn board_with(board_tiles: &[u8], placed: &[(usize, u8)]) -> Vec<u8> {
        let mut board_tiles = board_tiles.to_vec();
        for &(square, tile) in placed {
            board_tiles[square] = tile;
        }
        board_tiles
    }

    // one tile across the square at (lane, lane)
    #[inline]
    fn one_tile(lane: i8, tile: u8) -> movegen::Play {
        movegen::Play::Place {
            down: false,
            lane,
            idx: lane,
            word: [tile][..].into(),
            score: equity::Equity::ZERO,
        }
    }

    #[inline]
    fn exchange_of(n: usize) -> movegen::Play {
        movegen::Play::Exchange {
            tiles: vec![0u8; n][..].into(),
        }
    }

    // one inference of a move on a board by the watcher holding a rack, from
    // what it held before, on the tiny words with the empty klv: the leaves,
    // and what the inference carries on
    #[inline]
    fn infer_held(
        game_config: &game_config::GameConfig,
        (board_tiles, watcher_rack): (&[u8], &[u8]),
        play: &movegen::Play,
        held: Held<'_>,
    ) -> (Vec<(Vec<u8>, f64)>, Carried) {
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut leaves = PackedLeaves::new();
        let mut carried = Carried::default();
        kept_leaves_carried_into(
            &mut InferTables::new(game_config, &klv).unwrap(),
            &mut movegen::KurniaMoveGenerator::new(game_config),
            &movegen::BoardSnapshot::new(
                board_tiles,
                game_config,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            watcher_rack,
            (play, held),
            InferOptions {
                fuzz: FUZZ,
                threads: 1,
                weigh_passes: true,
            },
            (&mut leaves, Some(&mut carried)),
        )
        .unwrap();
        let leaves = (0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect();
        (leaves, carried)
    }

    // the weights made to sum to 1, by leave
    #[inline]
    fn normalized(
        leaves: impl IntoIterator<Item = (Vec<u8>, f64)>,
    ) -> std::collections::BTreeMap<Vec<u8>, f64> {
        let mut by_leave = std::collections::BTreeMap::<Vec<u8>, f64>::new();
        for (leave, weight) in leaves {
            *by_leave.entry(leave).or_default() += weight;
        }
        by_leave.retain(|_, weight| *weight > 0.0);
        let total = by_leave.values().sum::<f64>();
        by_leave.values_mut().for_each(|weight| *weight /= total);
        by_leave
    }

    #[inline]
    fn assert_same_leaves(
        chained: &[(Vec<u8>, f64)],
        reference: &std::collections::BTreeMap<Vec<u8>, f64>,
    ) {
        let chained = normalized(chained.iter().cloned());
        assert!(!chained.is_empty());
        assert_eq!(
            chained.keys().collect::<Vec<_>>(),
            reference.keys().collect::<Vec<_>>()
        );
        for (leave, weight) in &chained {
            let want = reference[leave];
            assert!(
                (weight / want - 1.0).abs() < 1e-12,
                "{leave:?} {weight} {want}"
            );
        }
    }

    // the tiny words, the empty klv, their lattice and leave table, and a
    // generator, for the references below
    struct Tiny {
        kwg: std::sync::Arc<kwg::Kwg<kwg::Node24>>,
        klv: klv::Klv<kwg::Node24>,
        tables: InferTables,
        move_generator: movegen::KurniaMoveGenerator,
    }

    #[inline]
    fn tiny(game_config: &game_config::GameConfig) -> Tiny {
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        Tiny {
            kwg: tiny_kwg(),
            tables: InferTables::new(game_config, &klv).unwrap(),
            klv,
            move_generator: movegen::KurniaMoveGenerator::new(game_config),
        }
    }

    // what a rack (a tally) gives up making a move on a board (the kernel
    // every inference weighs a rack by, for the references below to hold
    // fixed): its best on the board, by its own generation (the best play or
    // exchange, a pass only when forced, and for a pass the rack kept whole
    // too), less the move's value and what it keeps; each keep of an exchange
    // with its own
    #[inline]
    fn gaps_of(
        tiny: &mut Tiny,
        game_config: &game_config::GameConfig,
        (board_tiles, rack): (&[u8], &[u8]),
        play: &movegen::Play,
    ) -> Vec<(Vec<u8>, i32)> {
        let (lat, leave) = (&tiny.tables.lat, &tiny.tables.leave);
        let vocab_view = crate::movegen::Vocab::bare(&tiny.kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(board_tiles, game_config, &vocab_view, &tiny.klv);
        let rack_tiles = tiles_of(rack);
        tiny.move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &board_snapshot,
                rack: &rack_tiles,
                max_gen: 1,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let top = &tiny.move_generator.plays[0];
        let mut best = match &top.play {
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                i32::MIN / 4
                    + (0..=rack_tiles.len())
                        .map(|keep| census::best_keep_of(lat, leave, rack, keep).unwrap().0)
                        .max()
                        .unwrap()
                        .raw()
            }
            _ => top.equity.raw(),
        };
        let mut placed = vec![0u8; rack.len()];
        let (exchanged, value) = move_tiles_and_value(
            &mut play_scorer::PlayScorer::new(),
            &board_snapshot,
            play,
            &mut placed,
        )
        .unwrap();
        let worth = |kept: &[u8]| leave[lat.rank(kept).unwrap() as usize];
        match exchanged {
            Some(n) => tallies_of(rack, rack_tiles.len() - n)
                .into_iter()
                .map(|kept| {
                    let gap = best - worth(&kept);
                    (kept, gap)
                })
                .collect(),
            None => {
                if placed.iter().all(|&c| c == 0) {
                    best = best.max(worth(rack));
                }
                let kept = less(rack, &placed);
                let gap = best - (value + worth(&kept));
                vec![(kept, gap)]
            }
        }
    }

    // the ways to draw these of each letter out of these
    #[inline]
    fn ways(from: &[u8], drawn: &[u8]) -> f64 {
        (from.iter().zip(drawn))
            .map(|(&f, &d)| {
                if d > f {
                    0.0
                } else {
                    binom(f as usize, d as usize) as f64
                }
            })
            .product()
    }

    #[inline]
    fn less(a: &[u8], b: &[u8]) -> Vec<u8> {
        a.iter().zip(b).map(|(&x, &y)| x - y).collect()
    }

    #[inline]
    fn plus(a: &[u8], b: &[u8]) -> Vec<u8> {
        a.iter().zip(b).map(|(&x, &y)| x + y).collect()
    }

    #[inline]
    fn tally_of(num_letters: usize, tiles: &[u8]) -> Vec<u8> {
        let mut tally = vec![0u8; num_letters];
        for &tile in tiles {
            tally[tile as usize] += 1;
        }
        tally
    }

    #[inline]
    fn tiles_of(tally: &[u8]) -> Vec<u8> {
        (0u8..)
            .zip(tally)
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
            .collect()
    }

    // every tally of this many tiles out of these
    #[inline]
    fn tallies_of(from: &[u8], size: usize) -> Vec<Vec<u8>> {
        let mut cap = vec![0usize; from.len() + 1];
        for t in (0..from.len()).rev() {
            cap[t] = cap[t + 1] + from[t] as usize;
        }
        let mut all = Vec::new();
        each_tally_of_size(from, &cap, 0, size, &mut vec![0u8; from.len()], &mut |t| {
            all.push(t.to_vec())
        });
        all
    }

    // the posterior of each leave the mover kept, by every hidden history
    // through its moves (a placement, a pass, an exchange, a placement), its
    // draws after the first placement and the exchange (drawn before the tiles
    // thrown back went in), and the watcher's own placements and draws
    // between, the watcher's draws read as evidence; given the watcher's view
    // alone, each inference carried from the last weighs every leave as it
    // does
    #[test]
    #[inline]
    fn a_chain_of_inferences_weighs_each_leave_as_its_whole_history_does() {
        let game_config = game_config::make_exchange_test_game_config();
        let num_letters = game_config.alphabet().len() as usize;
        let fuzz = equity_fuzz(FUZZ).unwrap();
        let kernel = |gap: i32| (-f64::from(gap.max(0)) / fuzz).exp();
        // 81 on the board: unseen are an S, six T, four U, two V, two W, two
        // Y, an X, and the Z the watcher holds
        let board1 = board_of(&game_config, 81);
        let (t, u, v, y, z) = (20u8, 21u8, 22u8, 25u8, 26u8);
        let first = one_tile(7, y);
        let board2 = board_with(&board1, &[(7 * 15 + 7, y)]);
        // the watcher plays its Z and draws a U, then plays that and draws a
        // V, then plays that and draws a T
        let board3 = board_with(&board2, &[(9 * 15 + 9, z)]);
        let board4 = board_with(&board3, &[(11 * 15 + 11, u)]);
        let board5 = board_with(&board4, &[(13 * 15 + 13, v)]);
        let pass = exchange_of(0);
        let exchange = exchange_of(2);
        let fourth = one_tile(12, t);
        let (leaves1, carried1) = infer_held(&game_config, (&board1, &[z]), &first, Held::Any);
        let (leaves2, carried2) = infer_held(
            &game_config,
            (&board3, &[u]),
            &pass,
            Held::Kept(&carried1, &[]),
        );
        let (leaves3, carried3) = infer_held(
            &game_config,
            (&board4, &[v]),
            &exchange,
            Held::Kept(&carried2, &[]),
        );
        let (leaves4, _) = infer_held(
            &game_config,
            (&board5, &[t]),
            &fourth,
            Held::Kept(&carried3, &[]),
        );
        let mut pool1 = game_config.tiles_off_board(&board1).unwrap();
        game_config.take_rack(&mut pool1, &[z]).unwrap();
        let size1 = pool1.iter().map(|&c| c as usize).sum::<usize>();
        let one = |tile| tally_of(num_letters, &[tile]);
        let mut tiny = tiny(&game_config);
        let mut fourth_gaps = crate::fash::MyHashMap::<Vec<u8>, (Vec<u8>, i32)>::default();
        let mut posts = [(); 4].map(|_| std::collections::BTreeMap::<Vec<u8>, f64>::new());
        for rack1 in tallies_of(&pool1, 7) {
            if rack1[y as usize] == 0 {
                continue;
            }
            let prior = ways(&pool1, &rack1) / binom(size1, 7) as f64;
            let (kept1, gap1) =
                gaps_of(&mut tiny, &game_config, (&board1, &rack1), &first).remove(0);
            let w1 = prior * kernel(gap1);
            *posts[0].entry(tiles_of(&kept1)).or_default() += w1;
            let bag1 = less(&pool1, &rack1);
            for drew in tallies_of(&bag1, 1) {
                let w = w1 * ways(&bag1, &drew) / binom(size1 - 7, 1) as f64;
                // the watcher's U, drawn from what was left
                let left = less(&bag1, &drew);
                let w = w * ways(&left, &one(u)) / binom(size1 - 8, 1) as f64;
                if w == 0.0 {
                    continue;
                }
                let rack2 = plus(&kept1, &drew);
                let (_, gap2) =
                    gaps_of(&mut tiny, &game_config, (&board3, &rack2), &pass).remove(0);
                let w2 = w * kernel(gap2);
                *posts[1].entry(tiles_of(&rack2)).or_default() += w2;
                // the watcher's V, drawn from the rest
                let rest = less(&left, &one(u));
                let w = w2 * ways(&rest, &one(v)) / binom(size1 - 9, 1) as f64;
                if w == 0.0 {
                    continue;
                }
                let bag3 = less(&rest, &one(v));
                for (kept3, gap3) in gaps_of(&mut tiny, &game_config, (&board4, &rack2), &exchange)
                {
                    let w3 = w * kernel(gap3);
                    *posts[2].entry(tiles_of(&kept3)).or_default() += w3;
                    // the mover draws two, then throws back what it did not
                    // keep; the watcher plays its V and draws a T, and the
                    // mover places a T
                    let thrown = less(&rack2, &kept3);
                    for drew3 in tallies_of(&bag3, 2) {
                        let w = w3 * ways(&bag3, &drew3) / binom(size1 - 10, 2) as f64;
                        let rack3 = plus(&kept3, &drew3);
                        let bag4 = plus(&less(&bag3, &drew3), &thrown);
                        let w = w * ways(&bag4, &one(t)) / binom(size1 - 10, 1) as f64;
                        if w == 0.0 || rack3[t as usize] == 0 {
                            continue;
                        }
                        let (kept4, gap4) = fourth_gaps
                            .entry(rack3.clone())
                            .or_insert_with(|| {
                                gaps_of(&mut tiny, &game_config, (&board5, &rack3), &fourth)
                                    .remove(0)
                            })
                            .clone();
                        *posts[3].entry(tiles_of(&kept4)).or_default() += w * kernel(gap4);
                    }
                }
            }
        }
        let reference = posts.map(normalized);
        assert_same_leaves(&leaves1, &reference[0]);
        assert_same_leaves(&leaves2, &reference[1]);
        assert_same_leaves(&leaves3, &reference[2]);
        assert_same_leaves(&leaves4, &reference[3]);
        // past the exchange, the move weighed from any rack the unseen tiles
        // could make, or from the keeps alone as if their draw had come from
        // the bag with the tiles thrown back, is off by more than a hundredth
        // somewhere
        let off = |leaves: Vec<(Vec<u8>, f64)>| {
            normalized(leaves).iter().any(|(leave, weight)| {
                reference[3]
                    .get(leave)
                    .is_none_or(|want| (weight / want - 1.0).abs() > 0.01)
            })
        };
        let any = infer_held(&game_config, (&board5, &[t]), &fourth, Held::Any).0;
        assert!(off(any));
        let lat = census::MultisetLattice::new(num_letters, 7).unwrap();
        let start = lat.size_start(5);
        let mut weights = vec![0.0; lat.size_start(6) - start];
        for (leave, weight) in normalized(leaves3.iter().cloned()) {
            weights[lat.rank_bytes(&leave).unwrap() as usize - start] += weight;
        }
        let keeps = Carried {
            pool: carried3.pool.clone(),
            size: 5,
            weights: weights.into(),
        };
        let alone = infer_held(
            &game_config,
            (&board5, &[t]),
            &fourth,
            Held::Kept(&keeps, &[]),
        )
        .0;
        assert!(off(alone));
        // the watcher's draw is evidence: the pass weighed with the mover's
        // draw out of what is unseen now and none of the watcher's, as if it
        // had drawn nothing, is off by more than a hundredth somewhere
        let mut blind = carried1.clone();
        blind.pool = less(&carried1.pool, &one(u));
        let (blinded, _) = infer_held(
            &game_config,
            (&board3, &[u]),
            &pass,
            Held::Kept(&blind, &[]),
        );
        assert!(normalized(blinded).iter().any(|(leave, weight)| {
            reference[1]
                .get(leave)
                .is_none_or(|want| (weight / want - 1.0).abs() > 0.01)
        }));
    }

    // the watcher's exchange puts its tiles back after it draws, so the
    // mover's draw before could not hold them, and the watcher's draw is
    // evidence
    #[test]
    #[inline]
    fn a_chain_reads_the_watchers_exchange_and_draw_as_its_history_does() {
        let game_config = game_config::make_exchange_test_game_config();
        let num_letters = game_config.alphabet().len() as usize;
        let fuzz = equity_fuzz(FUZZ).unwrap();
        let kernel = |gap: i32| (-f64::from(gap.max(0)) / fuzz).exp();
        let board1 = board_of(&game_config, 83);
        let (t, u, y, z) = (20u8, 21u8, 25u8, 26u8);
        let first = one_tile(7, y);
        let board2 = board_with(&board1, &[(7 * 15 + 7, y)]);
        let second = one_tile(8, t);
        let (leaves1, carried1) = infer_held(&game_config, (&board1, &[z]), &first, Held::Any);
        // the watcher throws its Z back for a U
        let (leaves2, carried2) = infer_held(
            &game_config,
            (&board2, &[u]),
            &second,
            Held::Kept(&carried1, &[z]),
        );
        assert!(!carried2.is_empty());
        let mut pool1 = game_config.tiles_off_board(&board1).unwrap();
        game_config.take_rack(&mut pool1, &[z]).unwrap();
        let size1 = pool1.iter().map(|&c| c as usize).sum::<usize>();
        let one = |tile| tally_of(num_letters, &[tile]);
        let mut tiny = tiny(&game_config);
        let mut posts = [(); 2].map(|_| std::collections::BTreeMap::<Vec<u8>, f64>::new());
        for rack1 in tallies_of(&pool1, 7) {
            if rack1[y as usize] == 0 {
                continue;
            }
            let prior = ways(&pool1, &rack1) / binom(size1, 7) as f64;
            let (kept1, gap1) =
                gaps_of(&mut tiny, &game_config, (&board1, &rack1), &first).remove(0);
            let w1 = prior * kernel(gap1);
            *posts[0].entry(tiles_of(&kept1)).or_default() += w1;
            let bag1 = less(&pool1, &rack1);
            for drew in tallies_of(&bag1, 1) {
                let w = w1 * ways(&bag1, &drew) / binom(size1 - 7, 1) as f64;
                let left = less(&bag1, &drew);
                let w = w * ways(&left, &one(u)) / binom(size1 - 8, 1) as f64;
                let rack2 = plus(&kept1, &drew);
                if w == 0.0 || rack2[t as usize] == 0 {
                    continue;
                }
                let (kept2, gap2) =
                    gaps_of(&mut tiny, &game_config, (&board2, &rack2), &second).remove(0);
                *posts[1].entry(tiles_of(&kept2)).or_default() += w * kernel(gap2);
            }
        }
        let reference = posts.map(normalized);
        assert_same_leaves(&leaves1, &reference[0]);
        assert_same_leaves(&leaves2, &reference[1]);
        // no leave holds the Z, which was in the watcher's hand at the draw
        assert!(leaves2.iter().all(|(leave, _)| !leave.contains(&z)));
    }

    // a carried leave of nothing, weighing 1, out of what is unseen now,
    // weighs each rack as any rack the unseen tiles could make does, bit for
    // bit
    #[test]
    #[inline]
    fn a_carried_leave_of_nothing_weighs_each_rack_as_any_rack_does() {
        let english = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        for (on_board, play) in [
            (70, exchange_of(0)),
            (70, exchange_of(3)),
            (70, one_tile(7, 25)),
            (85, exchange_of(0)),
            (85, exchange_of(3)),
            (85, one_tile(7, 25)),
        ] {
            let board_tiles = board_of(&english, on_board);
            let mut unseen = english.tiles_off_board(&board_tiles).unwrap();
            english.take_rack(&mut unseen, &[26]).unwrap();
            let nothing = Carried {
                pool: unseen,
                size: 0,
                weights: vec![1.0].into(),
            };
            let infer = |held| {
                let mut leaves = PackedLeaves::new();
                kept_leaves_carried_into(
                    &mut InferTables::new(&english, &klv).unwrap(),
                    &mut movegen::KurniaMoveGenerator::new(&english),
                    &movegen::BoardSnapshot::new(
                        &board_tiles,
                        &english,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    &[26],
                    (&play, held),
                    InferOptions {
                        fuzz: FUZZ,
                        threads: 2,
                        weigh_passes: true,
                    },
                    (&mut leaves, None),
                )
                .unwrap();
                (0..leaves.len())
                    .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                    .collect::<Vec<_>>()
            };
            let any = infer(Held::Any);
            assert!(!any.is_empty());
            assert_eq!(infer(Held::Kept(&nothing, &[])), any);
        }
    }

    // an exchange's carry is the same, to the bit, on one thread, on two, and
    // on eight: its racks are cut into chunks of one size whatever the
    // threads, and the chunks' sums are added in their order (the racks here
    // fill more than two chunks)
    #[test]
    #[inline]
    fn an_exchanges_carry_is_the_same_on_any_number_of_threads() {
        let english = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_of(&english, 70);
        let mut pool = english.tiles_off_board(&board_tiles).unwrap();
        english.take_rack(&mut pool, &[26]).unwrap();
        assert!(count_tallies_of_size(&pool, 7) > 2 * WEIGH_ACROSS_THREADS_FROM);
        let carry_on = |threads| {
            let mut leaves = PackedLeaves::new();
            let mut carried = Carried::default();
            kept_leaves_carried_into(
                &mut InferTables::new(&english, &klv).unwrap(),
                &mut movegen::KurniaMoveGenerator::new(&english),
                &movegen::BoardSnapshot::new(
                    &board_tiles,
                    &english,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                &[26],
                (&exchange_of(3), Held::Any),
                InferOptions {
                    fuzz: FUZZ,
                    threads,
                    weigh_passes: true,
                },
                (&mut leaves, Some(&mut carried)),
            )
            .unwrap();
            assert!(!carried.is_empty());
            (
                (0..leaves.len())
                    .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                    .collect::<Vec<_>>(),
                carried.pool,
                carried.size,
                (carried.weights.iter())
                    .map(|weight| weight.to_bits())
                    .collect::<Vec<_>>(),
            )
        };
        let one = carry_on(1);
        assert_eq!(carry_on(2), one);
        assert_eq!(carry_on(8), one);
    }

    #[test]
    #[inline]
    fn an_exchanges_racks_drawn_in_place_are_the_ones_its_list_picks() {
        // in blocks of any size, a draw in place at a point picks the rack the
        // list of them picks there: at each rack's running sum, between two,
        // at 0, at the total, and past it
        let english = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_of(&english, 70);
        let mut tables = InferTables::new(&english, &klv).unwrap();
        let mut leaves = PackedLeaves::new();
        let mut carried = Carried::default();
        kept_leaves_carried_into(
            &mut tables,
            &mut movegen::KurniaMoveGenerator::new(&english),
            &movegen::BoardSnapshot::new(
                &board_tiles,
                &english,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &[26],
            (&exchange_of(3), Held::Any),
            InferOptions {
                fuzz: FUZZ,
                threads: 1,
                weigh_passes: true,
            },
            (&mut leaves, Some(&mut carried)),
        )
        .unwrap();
        exchange_racks_into(&mut tables, &carried, &mut leaves).unwrap();
        assert!(leaves.len() > 1);
        let total = leaves.total();
        let mut ats = vec![0.0, total, 2.0 * total];
        let mut run = 0.0;
        for i in 0..leaves.len() {
            let weight = leaves.weight(i);
            ats.extend([run, run + weight / 2.0]);
            run += weight;
        }
        for shift in [0, 1, 3, 5, RACKS_SHIFT] {
            let racks = ExchangeRacks::of_in_blocks(&tables, &carried, shift).unwrap();
            assert_eq!(racks.total().to_bits(), total.to_bits());
            let mut counts = vec![0u8; racks.num_letters()];
            for &at in &ats {
                racks.pick_into(at, &mut counts);
                let tiles = (0u8..)
                    .zip(counts.iter())
                    .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                    .collect::<Vec<_>>();
                assert_eq!(tiles, leaves.pick(at), "{shift} {at}");
            }
        }
        // given out and taken back (as infer_export and infer_import do), they
        // draw the same at every point, a weight below 0 weighing nothing; a
        // count of weights not the lattice's, or a weight not finite or not a
        // number, is refused
        let racks = ExchangeRacks::of(&tables, &carried).unwrap();
        assert_eq!(racks.pool(), &carried.pool[..]);
        let again =
            ExchangeRacks::from_weights(racks.pool(), racks.rack_size(), racks.weights().to_vec())
                .unwrap();
        assert_eq!(again.total().to_bits(), racks.total().to_bits());
        let (mut one, mut two) = (
            vec![0u8; racks.num_letters()],
            vec![0u8; again.num_letters()],
        );
        for &at in &ats {
            racks.pick_into(at, &mut one);
            again.pick_into(at, &mut two);
            assert_eq!(one, two, "{at}");
        }
        let refused = |weights: Vec<f64>| {
            ExchangeRacks::from_weights(racks.pool(), racks.rack_size(), weights).is_err()
        };
        let mut short = racks.weights().to_vec();
        short.pop();
        assert!(refused(short));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut weights = racks.weights().to_vec();
            weights[0] = bad;
            assert!(refused(weights), "{bad}");
        }
        let mut below = racks.weights().to_vec();
        let at = below.iter().position(|&weight| weight == 0.0).unwrap();
        below[at] = -1e-18;
        let below = ExchangeRacks::from_weights(racks.pool(), racks.rack_size(), below).unwrap();
        assert_eq!(below.total().to_bits(), racks.total().to_bits());
        for &at in &ats {
            racks.pick_into(at, &mut one);
            below.pick_into(at, &mut two);
            assert_eq!(one, two, "{at}");
        }
        let mut huge = racks.weights().to_vec();
        huge[0] = f64::MAX;
        huge[1] = f64::MAX;
        assert!(refused(huge));
        // walked one by one, they are the list's racks with its weights, in
        // its order, each at its place among the weights
        let mut walked = Vec::new();
        racks.each_rack(|i, counts, weight| {
            assert_eq!(racks.weights()[i].to_bits(), weight.to_bits());
            walked.push((tiles_of(counts), weight.to_bits()));
        });
        assert_eq!(
            walked,
            (0..leaves.len())
                .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                .collect::<Vec<_>>()
        );
        // a placement's carry is of leaves, not racks: none to draw
        let placed = Carried {
            pool: Vec::new(),
            size: english.rack_size() as usize - 1,
            weights: vec![1.0].into(),
        };
        assert!(ExchangeRacks::of(&tables, &placed).is_none());
    }

    #[test]
    #[inline]
    fn the_lean_arms_exchange_carries_each_racks_keep_drawn_up_from_its_bag() {
        // on the lean arm an exchange carries, from each rack it weighed with
        // its best keeps, each drawn up to a rack out of the bag the rack was
        // dealt from (the draw came before the tiles thrown back went in): by
        // every rack, keep, and draw, to a millionth of a millionth; and the
        // keeps it lists are those it lists with no carry asked for
        let english = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let num_letters = english.alphabet().len() as usize;
        let rack_size = english.rack_size() as usize;
        let fuzz = equity_fuzz(FUZZ).unwrap();
        for (on_board, thrown) in [(85, 3), (70, 1)] {
            let board_tiles = board_of(&english, on_board);
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let board_snapshot =
                movegen::BoardSnapshot::new(&board_tiles, &english, &vocab_view, &klv);
            let options = || InferOptions {
                fuzz: FUZZ,
                threads: 1,
                weigh_passes: false,
            };
            let mut tables = InferTables::new(&english, &klv).unwrap();
            let mut leaves = PackedLeaves::new();
            let mut carried = Carried::default();
            kept_leaves_carried_into_lean(
                &mut tables,
                &mut movegen::KurniaMoveGenerator::new(&english),
                &board_snapshot,
                &[26],
                (&exchange_of(thrown), Held::Any),
                options(),
                (&mut leaves, Some(&mut carried)),
            )
            .unwrap();
            let plain = kept_leaves_packed_lean(
                &mut InferTables::new(&english, &klv).unwrap(),
                &mut movegen::KurniaMoveGenerator::new(&english),
                &board_snapshot,
                &[26],
                &exchange_of(thrown),
                options(),
            )
            .unwrap();
            let list = |leaves: &PackedLeaves| {
                (0..leaves.len())
                    .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(list(&leaves), list(&plain));
            assert!(!leaves.is_empty() && carried.size == rack_size);
            assert_eq!(tables.ranks.len(), tables.racks.len());
            let mut pool = english.tiles_off_board(&board_tiles).unwrap();
            english.take_rack(&mut pool, &[26]).unwrap();
            let pool_size = pool.iter().map(|&c| c as usize).sum::<usize>();
            let lat = &tables.lat;
            let g0 = (tables.racks.iter().map(|&(_, gap, _)| gap.max(0)))
                .min()
                .unwrap();
            let mut reference = std::collections::BTreeMap::<Vec<u8>, f64>::new();
            let (mut rack, mut keep) = (vec![0u8; num_letters], vec![0u8; num_letters]);
            let mut keeps = Vec::new();
            for (&(_, gap, ln_prior), &rank) in tables.racks.iter().zip(&tables.ranks) {
                lat.unrank_in_lattice(rank as usize, &mut rack);
                let size = rack_size - thrown;
                census::best_keeps_in_lattice(lat, &tables.leave, &rack, size, &mut keeps);
                let weight = ln_prior.exp() * fuzz_ln_weight(gap, g0, fuzz).exp();
                let weight = weight / keeps.len() as f64;
                let bag = less(&pool, &rack);
                for &kept in &keeps {
                    lat.unrank_in_lattice(kept as usize, &mut keep);
                    for drew in tallies_of(&bag, thrown) {
                        let p = ways(&bag, &drew) / binom(pool_size - rack_size, thrown) as f64;
                        *reference.entry(tiles_of(&plus(&keep, &drew))).or_default() += weight * p;
                    }
                }
            }
            let reference = normalized(reference);
            let start = lat.size_start(rack_size);
            let total = carried.weights.iter().sum::<f64>();
            let mut stray = 0.0;
            for (rank, &weight) in (start..).zip(carried.weights.iter()) {
                if weight == 0.0 {
                    continue;
                }
                lat.unrank_in_lattice(rank, &mut rack);
                let share = weight / total;
                match reference.get(&tiles_of(&rack)) {
                    Some(&want) => assert!(
                        (share / want - 1.0).abs() < 1e-12,
                        "{on_board} {rack:?} {share} {want}"
                    ),
                    None => stray += share.abs(),
                }
            }
            assert!(stray < 1e-12, "{on_board} {stray}");
            for want_rack in reference.keys() {
                let at = lat.rank_bytes(want_rack).unwrap() as usize - start;
                assert!(carried.weights[at] > 0.0, "{on_board} {want_rack:?}");
            }
        }
    }

    #[test]
    #[inline]
    fn an_exchanges_racks_for_a_sim_are_its_carry_whole() {
        // after an exchange a sim is handed whole racks, not keeps: each of
        // the rack's size, each weighed as the carry weighs it, so that no
        // tile is filled up from a bag holding the tiles thrown back
        let english = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_of(&english, 70);
        let mut tables = InferTables::new(&english, &klv).unwrap();
        let mut leaves = PackedLeaves::new();
        let mut carried = Carried::default();
        kept_leaves_carried_into(
            &mut tables,
            &mut movegen::KurniaMoveGenerator::new(&english),
            &movegen::BoardSnapshot::new(
                &board_tiles,
                &english,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &[26],
            (&exchange_of(3), Held::Any),
            InferOptions {
                fuzz: FUZZ,
                threads: 1,
                weigh_passes: true,
            },
            (&mut leaves, Some(&mut carried)),
        )
        .unwrap();
        assert!(!carried.is_empty());
        assert!((0..leaves.len()).all(|i| leaves.leave(i).len() == 4));
        exchange_racks_into(&mut tables, &carried, &mut leaves).unwrap();
        let rack_size = english.rack_size() as usize;
        let nonzero = carried
            .weights
            .iter()
            .filter(|&&weight| weight > 0.0)
            .count();
        assert_eq!(leaves.len(), nonzero);
        let lat = &tables.lat;
        let start = lat.size_start(rack_size);
        let mut tally = vec![0u8; carried.pool.len()];
        let mut i = 0;
        for (rank, &weight) in (start..).zip(carried.weights.iter()) {
            if weight > 0.0 {
                lat.unrank_in_lattice(rank, &mut tally);
                let rack = (0u8..)
                    .zip(tally.iter())
                    .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                    .collect::<Vec<_>>();
                assert_eq!(leaves.leave(i), rack);
                assert_eq!(leaves.weight(i).to_bits(), weight.to_bits());
                i += 1;
            }
        }
        // every rack is one the unseen tiles could deal
        assert!((0..leaves.len()).all(|i| {
            let mut left = carried.pool.clone();
            leaves.leave(i).iter().all(|&tile| {
                let count = &mut left[tile as usize];
                *count > 0 && {
                    *count -= 1;
                    true
                }
            })
        }));
        // a placement's carry is of leaves, not racks: its keeps stay
        let before = (0..leaves.len())
            .map(|i| leaves.leave(i).to_vec())
            .collect::<Vec<_>>();
        let placed = Carried {
            pool: Vec::new(),
            size: rack_size - 1,
            weights: vec![1.0].into(),
        };
        exchange_racks_into(&mut tables, &placed, &mut leaves).unwrap();
        assert_eq!(
            (0..leaves.len())
                .map(|i| leaves.leave(i).to_vec())
                .collect::<Vec<_>>(),
            before
        );
    }

    #[test]
    #[inline]
    fn the_sheet_and_generating_each_rack_weigh_racks_alike() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let alphabet = game_config.alphabet();
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut board_tiles = vec![0u8; 15 * 15];
        let mut square = 0;
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                if square < 79 {
                    board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                    square += 1;
                }
            }
        }
        // one A moved to the middle, so that the unseen Ts have somewhere to
        // go
        board_tiles[7 * 15 + 7] = board_tiles[2];
        board_tiles.copy_within(3..79, 2);
        board_tiles[78] = 0;
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let mut pool = game_config.tiles_off_board(&board_tiles).unwrap();
        game_config.take_rack(&mut pool, &[26]).unwrap();
        let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
        let mut tables = InferTables::new(&game_config, &klv).unwrap();
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        infer_sheet_for(
            &mut move_generator,
            &board_tiles,
            SpellTables {
                game_config: &game_config,
                graphs: &crate::movegen::Vocab::bare(&kwg),
                klv: &klv,
                lat: &tables.lat,
            },
            &pool,
            true,
            (&mut tables.movegen_rack, &mut tables.blank_deltas),
            &mut tables.sheet,
        )
        .unwrap();
        let ln_binom = LnBinom::new(pool_size);
        let is = InferSheet {
            lat: &tables.lat,
            sheet: &tables.sheet,
            leave: &tables.leave,
            ln_binom: &ln_binom,
        };
        let mut one_t = vec![0u8; pool.len()];
        one_t[20] = 1;
        let none = vec![0u8; pool.len()];
        let tiles = |which: usize| match which {
            0 => MoveTiles::Placed(&one_t),
            1 => MoveTiles::Placed(&none),
            _ => MoveTiles::Exchanged(which * 3 - 5),
        };
        for (which, value) in [(0, 2000), (1, 0), (2, 0), (4, 0)] {
            let mut by_sheet = Vec::new();
            weigh_racks_from::<true>(
                &is,
                &pool,
                (tiles(which), value),
                1,
                &mut WeighScratch::new(),
                &mut |rank, ln_prior, gap, kept| {
                    by_sheet.push((rank, ln_prior.to_bits(), gap, kept));
                },
                None,
            )
            .unwrap();
            assert!(by_sheet.iter().any(|&(_, _, gap, _)| gap != by_sheet[0].2));
            let mut by_generation = Vec::new();
            weigh_racks_by_generation::<true, _, _, _>(
                &mut move_generator,
                &board_snapshot,
                &is,
                &pool,
                ObservedMove {
                    tiles: tiles(which),
                    value,
                },
                &mut WeighScratch::new(),
                (
                    &mut |rank, ln_prior, gap, kept| {
                        by_generation.push((rank, ln_prior.to_bits(), gap, kept));
                    },
                    None,
                ),
            )
            .unwrap();
            assert_eq!(by_generation, by_sheet, "{which}");
        }
    }

    #[test]
    #[inline]
    fn each_prefix_of_size_cuts_the_tallies_where_it_is_told() {
        // the tallies of m tiles from a pool, walked prefix by prefix from any
        // letter k, are each_tally_of_size's in its order; k 0 is one prefix
        // (nothing yet, m to draw), k past the last letter is every tally with
        // nothing left to draw; and count_tallies_of_size counts them
        let avail = [3u8, 2, 2, 1];
        let mut cap = vec![0usize; avail.len() + 1];
        for t in (0..avail.len()).rev() {
            cap[t] = cap[t + 1] + avail[t] as usize;
        }
        for m in 0..=8 {
            let mut whole = Vec::new();
            let mut cur = vec![0u8; avail.len()];
            each_tally_of_size(&avail, &cap, 0, m, &mut cur, &mut |tally| {
                whole.push(tally.to_vec());
            });
            assert_eq!(whole.len(), count_tallies_of_size(&avail, m), "{m}");
            for k in 0..=avail.len() {
                cur.iter_mut().for_each(|c| *c = 0);
                let mut prefixes = Vec::new();
                each_prefix_of_size(&avail, &cap, 0, k, m, &mut cur, &mut |prefix, left| {
                    prefixes.push((prefix.to_vec(), left));
                });
                let mut by_prefix = Vec::new();
                for (prefix, left) in &prefixes {
                    cur[..k].copy_from_slice(prefix);
                    each_tally_of_size(&avail, &cap, k, *left, &mut cur, &mut |tally| {
                        by_prefix.push(tally.to_vec());
                    });
                }
                assert_eq!(by_prefix, whole, "{m} tiles from letter {k}");
                if k == 0 {
                    assert_eq!(prefixes, vec![(Vec::new(), m)]);
                } else if k == avail.len() {
                    assert_eq!(prefixes.len(), whole.len());
                    assert!(prefixes.iter().all(|(_, left)| *left == 0));
                }
            }
        }
    }

    #[test]
    #[inline]
    fn the_racks_weighed_on_threads_are_the_one_threads_in_its_order() {
        // a pool dealing more racks than WEIGH_ACROSS_THREADS_FROM: on 1, 3,
        // and 7 threads the same racks in the same order, bit for bit, for a
        // placed move, a pass, and an exchange
        let lat = census::MultisetLattice::new(9, 7).unwrap();
        let mut sheet = vec![0i32; lat.len()];
        let mut leave = vec![0i32; lat.len()];
        for (idx, (s, l)) in sheet.iter_mut().zip(leave.iter_mut()).enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            *s = h.rem_euclid(30000) - 10000;
            *l = h.wrapping_mul(2246822519u32 as i32).rem_euclid(8000) - 4000;
        }
        let pool = [9u8, 8, 8, 7, 7, 7, 6, 6, 5];
        let ln_binom = LnBinom::new(pool.iter().map(|&c| c as usize).sum());
        let is = InferSheet {
            lat: &lat,
            sheet: &sheet,
            leave: &leave,
            ln_binom: &ln_binom,
        };
        let placed = [0u8, 1, 0, 0, 0, 0, 1, 0, 0];
        let none = [0u8; 9];
        let tiles = |which: usize| match which {
            0 => MoveTiles::Placed(&placed[..]),
            1 => MoveTiles::Placed(&none[..]),
            _ => MoveTiles::Exchanged(3),
        };
        for (which, value, left) in [(0, 1234, 5), (1, 0, 7), (2, 0, 7)] {
            let mut avail = pool;
            if which == 0 {
                for (a, &p) in avail.iter_mut().zip(&placed) {
                    *a -= p;
                }
            }
            let count = count_tallies_of_size(&avail, left);
            assert!(count >= WEIGH_ACROSS_THREADS_FROM, "{which}: {count}");
            let mut scratch = WeighScratch::new();
            let mut weighed_on = |threads: usize| {
                let mut got = Vec::new();
                weigh_racks(
                    &is,
                    &pool,
                    tiles(which),
                    value,
                    threads,
                    &mut scratch,
                    &mut |rank, ln_prior, gap, kept| {
                        got.push((rank, ln_prior.to_bits(), gap, kept));
                    },
                )
                .unwrap();
                got
            };
            let one = weighed_on(1);
            assert_eq!(one.len(), count, "{which}");
            assert_eq!(weighed_on(7), one, "{which} on 7 threads");
            assert_eq!(weighed_on(3), one, "{which} on 3 threads");
        }
    }

    // a leave's weight is its racks' weights added in the order the racks
    // come: here each leave's first rack weighs 1 and its next three a little
    // over half of 1's last place each, so that in that order each lifts the
    // sum by a place, where the small ones first would lift it by two in all;
    // a rack of weight 0 (at fuzz 0, past the smallest gap) adds no leave, a
    // gap below 0 counts as 0, and the leaves come in the lattice's order
    #[test]
    #[inline]
    fn a_leaves_weight_adds_its_racks_weights_in_the_order_they_come() {
        let small = (0.75 * f64::EPSILON).ln();
        let mut racks = Vec::new();
        for round in 0..4 {
            for leave in (0..32u32).rev() {
                racks.push((leave, 0, if round == 0 { 0.0 } else { small }));
            }
        }
        racks.push((40, 5, 0.0));
        racks.push((50, -3, 0.0));
        let s = small.exp();
        let want = ((1.0 + s) + s) + s;
        let mut got = Vec::new();
        weights_by_leave(&racks, (&mut 0, 0.0), &mut got, (&mut 0, &mut true, None));
        let got = (got.into_iter())
            .map(|(leave, _, weight)| (leave, weight))
            .collect::<Vec<_>>();
        let mut expected = (0..32u32).map(|leave| (leave, want)).collect::<Vec<_>>();
        expected.push((50, 1.0));
        assert_eq!(got, expected);
    }

    // a pass keeps the whole rack, and at a fuzz too large for any gap to
    // count each rack weighs its chance to be dealt: every rack of the 20
    // unseen tiles, each weighing the ways it is dealt over all the deals
    #[test]
    #[inline]
    fn a_pass_at_a_vast_fuzz_weighs_each_rack_by_its_deals() {
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let leaves = leaves_after(79, &pass, 1e300);
        // the pool: every tile but the board's first 79 and the watcher's Z
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let mut pool = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile) as usize)
            .collect::<Vec<_>>();
        let mut on_board = 79;
        for count in pool.iter_mut() {
            let taken = (*count).min(on_board);
            *count -= taken;
            on_board -= taken;
        }
        pool[26] -= 1;
        assert_eq!(pool.iter().sum::<usize>(), 20);
        let deals = binom(20, 7) as f64;
        let mut ways_in_all = 0;
        for (leave, weight) in &leaves {
            assert_eq!(leave.len(), 7);
            let mut tally = vec![0usize; pool.len()];
            for &tile in leave {
                tally[tile as usize] += 1;
            }
            let ways = (pool.iter().zip(&tally))
                .map(|(&u, &r)| binom(u, r))
                .product::<u64>();
            ways_in_all += ways;
            let want = ways as f64 / deals;
            assert!(
                (weight - want).abs() <= want * 1e-12,
                "{leave:?}: {weight} against {want}"
            );
        }
        assert_eq!(ways_in_all, binom(20, 7));
    }

    // packed leaves keep each leave and weight in the order pushed (the empty
    // leave, the blank, more tiles than a rack, any tile byte at all), refuse
    // a weight below 0, infinite, or not a number, and draw the first leave
    // whose running sum passes the draw, never one of weight 0
    #[test]
    #[inline]
    fn packed_leaves_keep_their_order_and_draw_by_weight() {
        let pushed: [(&[u8], f64); 4] = [
            (&[], 1.5),
            (&[0, 0, 5], 0.0),
            (&[63, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 2.0),
            (&[u8::MAX], 0.5),
        ];
        let mut packed = PackedLeaves::new();
        assert!(packed.is_empty());
        for (tiles, weight) in pushed {
            packed.push(tiles, weight).unwrap();
        }
        assert_eq!(packed.len(), 4);
        for (i, (tiles, weight)) in pushed.iter().enumerate() {
            assert_eq!(packed.leave(i), *tiles);
            assert_eq!(packed.weight(i), *weight);
        }
        // running sums 1.5, 1.5, 3.5, 4
        assert_eq!(packed.total(), 4.0);
        for (at, i) in [
            (0.0, 0),
            (1.499, 0),
            (1.5, 2),
            (3.499, 2),
            (3.5, 3),
            (3.999, 3),
        ] {
            assert_eq!(packed.pick(at), pushed[i].0, "{at}");
        }
        for wrong in [-1.0, f64::INFINITY, f64::NAN] {
            assert!(packed.push(&[1], wrong).is_err(), "{wrong}");
        }
        assert_eq!(packed.len(), 4);
        // made to sum to 1: running sums 0.375, 0.375, 0.875, 1
        packed.normalize();
        assert_eq!(packed.weight(2), 0.5);
        assert_eq!(packed.total(), 1.0);
        assert_eq!(packed.pick(0.375), pushed[2].0);
        // a push after normalizing runs on from the normalized sum
        packed.push(&[2], 1.0).unwrap();
        assert_eq!(packed.total(), 2.0);
        assert_eq!(packed.pick(1.5), [2]);
        // a weight that would take the sum past finite is refused, the list as
        // it was
        assert!(packed.push(&[3], f64::MAX).is_ok());
        assert!(packed.push(&[3], f64::MAX).is_err());
        assert_eq!(packed.len(), 6);
        assert!(packed.total().is_finite());
        // a list of none picks no tiles
        assert!(PackedLeaves::default().pick(0.0).is_empty());
    }

    #[test]
    #[inline]
    fn binom_counts_exactly() {
        assert_eq!(binom(5, 2), 10);
        assert_eq!(binom(0, 0), 1);
        assert_eq!(binom(3, 5), 0);
        assert_eq!(binom(100, 7), 16007560800);
    }

    // every word of two or three tiles from A, E, and T, and one of ten that
    // starts TEA, the one word that plays a whole rack
    #[inline]
    fn reply_kwg() -> kwg::Kwg<kwg::Node24> {
        const LETTERS: [u8; 3] = [1, 5, 20];
        let mut words = vec![[20u8, 5, 1, 1, 5, 20, 1, 5, 20, 1][..].into()];
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap()
    }

    // a board holding every tile but the pool's and the mover's: TEA across
    // row 11 from its first column, and the rest filling the rows from the top
    // (a blank as A), too far from TEA for a move near it to touch
    #[inline]
    fn reply_board(game_config: &game_config::GameConfig, pool: &[u8], mover: &[u8]) -> Vec<u8> {
        let alphabet = game_config.alphabet();
        let mut rest = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for (r, &p) in rest.iter_mut().zip(pool) {
            *r -= p;
        }
        for &tile in mover {
            rest[tile as usize] -= 1;
        }
        let mut board_tiles = vec![0u8; 15 * 15];
        for (col, tile) in [20u8, 5, 1].into_iter().enumerate() {
            board_tiles[11 * 15 + col] = tile;
            rest[tile as usize] -= 1;
        }
        let mut square = 0;
        for (tile, &count) in (0u8..).zip(&rest) {
            for _ in 0..count {
                board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                square += 1;
            }
        }
        assert!(square <= 6 * 15, "the rest reach row 6");
        board_tiles
    }

    // every full rack the pool deals, as a tally, with what generating its
    // moves on the board after the move finds: its best move's equity (a pass
    // only when forced), and whether a move plays it whole
    #[inline]
    fn movegen_replies<N: kwg::Node, L: kwg::Node>(
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        pool: &[u8],
    ) -> Vec<(Vec<u8>, i32, bool)> {
        let rack_size = board_snapshot.game_config.rack_size() as usize;
        let mut cap = vec![0usize; pool.len() + 1];
        for t in (0..pool.len()).rev() {
            cap[t] = cap[t + 1] + pool[t] as usize;
        }
        let mut move_generator = movegen::KurniaMoveGenerator::new(board_snapshot.game_config);
        let mut replies = Vec::new();
        let mut cur = vec![0u8; pool.len()];
        each_tally_of_size(pool, &cap, 0, rack_size, &mut cur, &mut |tally| {
            let rack = (0u8..)
                .zip(tally)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                .collect::<Vec<_>>();
            move_generator
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot,
                    rack: &rack,
                    max_gen: 1 << 20,
                    num_exchanges_by_this_player: 0,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                })
                .unwrap();
            let plays = &move_generator.plays;
            let best = plays
                .iter()
                .map(|valued| valued.equity.raw())
                .max()
                .unwrap();
            let bingo = plays.iter().any(|valued| {
                matches!(&valued.play, movegen::Play::Place { word, .. }
                    if word.iter().filter(|&&tile| tile != 0).count() == rack_size)
            });
            replies.push((tally.to_vec(), best, bingo));
        });
        replies
    }

    // those racks' reply, each counted as often as the pool deals it
    #[inline]
    fn reply_by_deals(pool: &[u8], replies: &[(Vec<u8>, i32, bool)]) -> Reply {
        let mut sums = ReplySums::default();
        for (tally, best, bingo) in replies {
            let deals = (tally.iter().zip(pool))
                .map(|(&r, &u)| binom(u as usize, r as usize))
                .product::<u64>();
            sums.deals += deals;
            sums.equity += i128::from(deals) * i128::from(*best);
            sums.squares += i128::from(deals) * (i128::from(*best) * i128::from(*best));
            if *bingo {
                sums.bingos += deals;
            }
        }
        sums.reply(sums.deals)
    }

    // those racks' reply when the rack is a kept leave, by its weight, drawn
    // to full from the rest of the pool: each rack weighed by every leave it
    // holds, times the chance of drawing the rest
    #[inline]
    fn reply_by_kept(
        pool: &[u8],
        replies: &[(Vec<u8>, i32, bool)],
        kept: &[(Vec<u8>, f64)],
    ) -> Reply {
        let rack_size = replies[0].0.iter().map(|&c| c as usize).sum::<usize>();
        let pool_size = pool.iter().map(|&c| c as usize).sum::<usize>();
        let (mut weight, mut equity, mut squares, mut bingos) = (0.0, 0.0, 0.0, 0.0);
        for (tally, best, bingo) in replies {
            let mut chance = 0.0;
            for (tiles, w) in kept {
                let mut leave = vec![0u8; pool.len()];
                for &tile in tiles {
                    leave[tile as usize] += 1;
                }
                if leave.iter().zip(tally).any(|(&l, &r)| l > r) {
                    continue;
                }
                let draws = (0..pool.len())
                    .map(|t| {
                        binom(
                            (pool[t] - leave[t]) as usize,
                            (tally[t] - leave[t]) as usize,
                        )
                    })
                    .product::<u64>();
                chance += w * draws as f64
                    / binom(pool_size - tiles.len(), rack_size - tiles.len()) as f64;
            }
            let value = f64::from(*best);
            weight += chance;
            equity += chance * value;
            squares += chance * value * value;
            if *bingo {
                bingos += chance;
            }
        }
        let scale = f64::from(equity::SCALE);
        let mean = equity / weight;
        Reply {
            mean: mean / scale,
            variance: (squares / weight - mean * mean) / (scale * scale),
            bingo: bingos / weight,
        }
    }

    // a reply within a rounding of another
    #[inline]
    fn about(a: &Reply, b: &Reply) -> bool {
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0);
        near(a.mean, b.mean) && near(a.variance, b.variance) && near(a.bingo, b.bingo)
    }

    // the reply to a move is what generating every rack's moves finds, the
    // racks weighed by the ways the pool deals them, on threads: with
    // exchanges and a bingo in reach, after a placement; with an exchange left
    // only before the mover draws, after a pass or an exchange; and with racks
    // that can only pass, one of them a leave the table values. None when the
    // bag is empty after the mover draws, or the pool holds less than a rack
    #[test]
    #[inline]
    fn a_reply_is_every_racks_best_move_weighed_by_its_deals() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(reply_kwg());
        let klv = klv::kbwg_from_bytes_alloc(klv::make_klv2(&[
            (&[0], 25.0),
            (&[1], 1.5),
            (&[5], 2.0),
            (&[10, 11, 17, 22, 23, 24, 25], -12.0),
            (&[17], -7.0),
            (&[19], 8.0),
            (&[19, 19], 10.0),
            (&[20], 0.5),
            (&[26], 3.0),
        ]))
        .unwrap();
        let mut tables = InferTables::new(&game_config, &klv).unwrap();
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mover = [1u8, 5, 20, 18, 9, 14, 15];
        let tally = |counts: &[(u8, u8)]| {
            let mut tally = vec![0u8; game_config.alphabet().len() as usize];
            for &(tile, count) in counts {
                tally[tile as usize] = count;
            }
            tally
        };
        // 23 tiles: a bag of 16, exchanges left after any move
        let big = tally(&[
            (0, 1),
            (1, 4),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 3),
            (6, 1),
            (17, 1),
            (19, 2),
            (20, 3),
            (24, 1),
            (26, 1),
        ]);
        // 14 tiles: a bag of 7, so an exchange only before the mover draws
        let mid = tally(&[
            (0, 1),
            (1, 3),
            (2, 1),
            (5, 2),
            (17, 1),
            (19, 2),
            (20, 2),
            (24, 1),
            (26, 1),
        ]);
        // 10 tiles: a bag of 3, no exchange
        let small = tally(&[(0, 1), (1, 3), (5, 2), (19, 1), (20, 2), (26, 1)]);
        // 9 tiles, one an A: a rack without it can only pass, and the leave of
        // the seven that are neither the A nor the Z is valued
        let dead = tally(&[
            (1, 1),
            (10, 1),
            (11, 1),
            (17, 1),
            (22, 1),
            (23, 1),
            (24, 1),
            (25, 1),
            (26, 1),
        ]);
        // an A under TEA's T, making TA
        let ta = movegen::Play::Place {
            down: true,
            lane: 0,
            idx: 11,
            word: [0, 1][..].into(),
            score: equity::Equity::new(2),
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let exchange = movegen::Play::Exchange {
            tiles: [18, 9][..].into(),
        };
        let reply_on = |tables: &mut InferTables,
                        move_generator: &mut movegen::KurniaMoveGenerator,
                        board_tiles: &[u8],
                        kept: &[(Vec<u8>, f64)],
                        play: &movegen::Play,
                        threads: usize|
         -> error::Returns<Option<Reply>> {
            let mut packed = PackedLeaves::new();
            for (tiles, weight) in kept {
                packed.push(tiles, *weight)?;
            }
            reply_to(
                tables,
                move_generator,
                &movegen::BoardSnapshot::new(
                    board_tiles,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                &mover,
                &packed,
                play,
                threads,
            )
        };
        // what the opponent's last move kept: two tiles, one, none, or a whole
        // rack, each with its weight; and for the dead pool, its A or JK
        let kept_big = [
            (vec![1, 5], 2.0),
            (vec![20], 1.0),
            (vec![], 0.5),
            (vec![0, 1, 1, 5, 5, 20, 20], 0.25),
        ];
        let kept_dead = [(vec![1], 3.0), (vec![10, 11], 1.0)];
        for (name, pool, play, bingo, kept) in [
            ("big, TA", &big, &ta, true, &kept_big[..]),
            ("mid, a pass", &mid, &pass, true, &kept_big[1..3]),
            ("mid, an exchange", &mid, &exchange, true, &kept_big[1..3]),
            ("dead, TA", &dead, &ta, false, &kept_dead),
        ] {
            let board_tiles = reply_board(&game_config, pool, &mover);
            let mut after = board_tiles.clone();
            if let movegen::Play::Place { .. } = play {
                after[12 * 15] = 1;
            }
            let replies = movegen_replies(
                &movegen::BoardSnapshot::new(
                    &after,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                pool,
            );
            let want = reply_by_deals(pool, &replies);
            assert_eq!(want.bingo > 0.0, bingo, "[{name}] a rack plays whole");
            let want_kept = reply_by_kept(pool, &replies, kept);
            let mut on = |kept| {
                reply_on(
                    &mut tables,
                    &mut move_generator,
                    &board_tiles,
                    kept,
                    play,
                    4,
                )
                .unwrap()
                .unwrap()
            };
            assert_eq!(on(&[]), want, "[{name}]");
            let got = on(kept);
            assert!(
                about(&got, &want_kept),
                "[{name}] kept: {got:?}, not {want_kept:?}"
            );
        }
        // a kept leave the pool does not hold, or one of no weight, is
        // refused; so are leaves weighing nothing at all
        let board_tiles = reply_board(&game_config, &big, &mover);
        for kept in [
            &[(vec![18], 1.0)][..],
            &[(vec![1], f64::NAN)],
            &[(vec![1], 0.0)],
        ] {
            assert!(
                reply_on(&mut tables, &mut move_generator, &board_tiles, kept, &ta, 1).is_err(),
                "{kept:?}"
            );
        }
        // a blank the mover does not hold
        let blank_ta = movegen::Play::Place {
            down: true,
            lane: 0,
            idx: 11,
            word: [0, 0x81][..].into(),
            score: equity::Equity::ZERO,
        };
        assert!(
            reply_on(
                &mut tables,
                &mut move_generator,
                &board_tiles,
                &[],
                &blank_ta,
                1
            )
            .is_err()
        );
        // an exchange from a bag too small for one
        let board_tiles = reply_board(&game_config, &small, &mover);
        assert!(
            reply_on(
                &mut tables,
                &mut move_generator,
                &board_tiles,
                &[],
                &exchange,
                1
            )
            .is_err()
        );
        // the mover's draw empties the bag: three placed, three in it
        let tae = movegen::Play::Place {
            down: true,
            lane: 0,
            idx: 11,
            word: [0, 1, 5, 20][..].into(),
            score: equity::Equity::new(0),
        };
        let board_tiles = reply_board(&game_config, &small, &mover);
        assert_eq!(
            reply_on(&mut tables, &mut move_generator, &board_tiles, &[], &tae, 1).unwrap(),
            None
        );
        // the pool holds less than a rack
        let six = tally(&[(1, 3), (5, 2), (20, 1)]);
        let board_tiles = reply_board(&game_config, &six, &mover);
        assert_eq!(
            reply_on(
                &mut tables,
                &mut move_generator,
                &board_tiles,
                &[],
                &pass,
                1
            )
            .unwrap(),
            None
        );
    }

    #[test]
    #[inline]
    fn a_woadwage_sheet_holds_each_racks_brute_force_best() {
        use crate::movegen::tests::{
            WoadwageToyRules, woadwage_brute_keys, woadwage_key_play, woadwage_rng,
            woadwage_toy_boards, woadwage_toy_rack, woadwage_toy_rules,
        };
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut seed = 407u64;
        let (mut racks_checked, mut played, mut inferred) = (0usize, 0usize, 0usize);
        let mut two_blank_plays = 0usize;
        let mut scorer = play_scorer::PlayScorer::new();
        for jumbled in [false, true] {
            for side in [5i8, 7] {
                let WoadwageToyRules(mut gc, kwg, explicit) = woadwage_toy_rules(side, jumbled);
                let game_config::GameConfig::Static(rules) = &mut gc;
                rules.rack_size = 3;
                let gc = gc;
                let lat = census::MultisetLattice::new(27, 3).unwrap();
                let mut move_generator = movegen::KurniaMoveGenerator::new(&gc);
                for board_tiles in woadwage_toy_boards(side, &explicit, &mut seed, 2, 4) {
                    let mut pool = vec![0u8; 27];
                    pool[0] = (woadwage_rng(&mut seed) % 3) as u8;
                    for count in &mut pool[1..5] {
                        *count = (woadwage_rng(&mut seed) % 3) as u8;
                    }
                    let mut sheet = Vec::new();
                    infer_sheet_for(
                        &mut move_generator,
                        &board_tiles,
                        SpellTables {
                            game_config: &gc,
                            graphs: &crate::movegen::Vocab::bare(&kwg),
                            klv: &klv,
                            lat: &lat,
                        },
                        &pool,
                        true,
                        (&mut Vec::new(), &mut Vec::new()),
                        &mut sheet,
                    )
                    .unwrap();
                    let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
                    let board_snapshot =
                        movegen::BoardSnapshot::new(&board_tiles, &gc, &vocab_view, &klv);
                    let phase = BoardPhase::of_board(&board_tiles, &gc);
                    let mut tally = vec![0u8; 27];
                    let mut each = |tally: &[u8]| {
                        let rack = (0u8..)
                            .zip(tally.iter())
                            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                            .collect::<Vec<_>>();
                        let mut want = 0;
                        for key in woadwage_brute_keys(side, &board_tiles, &rack, &explicit) {
                            if key.3.iter().filter(|&&tile| tile != 0).count() != rack.len() {
                                continue;
                            }
                            let play = woadwage_key_play(side, &board_tiles, &key);
                            let movegen::Play::Place {
                                down, idx, word, ..
                            } = &play
                            else {
                                unreachable!();
                            };
                            let score = scorer.compute_score(&board_snapshot, &play)
                                + opening_adjustment(phase.clone(), &gc, *down, *idx, word)
                                    .unwrap();
                            want = want.max(score);
                            played += 1;
                            two_blank_plays += usize::from(tally[0] == 2);
                        }
                        let got = sheet[lat.rank(tally).unwrap() as usize];
                        assert_eq!(got, want, "{jumbled} {side} {rack:?} {board_tiles:?}");
                        racks_checked += 1;
                    };
                    fn walk(
                        tile: usize,
                        left: usize,
                        pool: &[u8],
                        tally: &mut [u8],
                        each: &mut impl FnMut(&[u8]),
                    ) {
                        if tile == 5 {
                            if left < 3 {
                                each(tally);
                            }
                            return;
                        }
                        for count in 0..=(pool[tile] as usize).min(left) {
                            tally[tile] = count as u8;
                            walk(tile + 1, left - count, pool, tally, each);
                        }
                        tally[tile] = 0;
                    }
                    walk(0, 3, &pool, &mut tally, &mut each);
                    let best_of = |rack: &[u8], scorer: &mut play_scorer::PlayScorer| {
                        woadwage_brute_keys(side, &board_tiles, rack, &explicit)
                            .iter()
                            .map(|key| {
                                let play = woadwage_key_play(side, &board_tiles, key);
                                let movegen::Play::Place {
                                    down, idx, word, ..
                                } = &play
                                else {
                                    unreachable!();
                                };
                                let value = scorer.compute_score(&board_snapshot, &play)
                                    + opening_adjustment(phase.clone(), &gc, *down, *idx, word)
                                        .unwrap();
                                (value, play)
                            })
                            .max_by_key(|(value, _)| *value)
                    };
                    let rack =
                        woadwage_toy_rack(&mut seed, crate::movegen::tests::woadwage_toy_longest());
                    let Some((value, mut play)) = best_of(&rack, &mut scorer) else {
                        continue;
                    };
                    let scored = scorer.compute_score(&board_snapshot, &play);
                    let movegen::Play::Place { word, score, .. } = &mut play else {
                        unreachable!();
                    };
                    *score = equity::Equity::new(scored);
                    let placed = word
                        .iter()
                        .filter(|&&tile| tile != 0)
                        .map(|&tile| if tile & 0x80 != 0 { 0 } else { tile })
                        .collect::<Vec<_>>();
                    let Ok(mut unseen) = gc.tiles_off_board(&board_tiles) else {
                        continue;
                    };
                    if gc.take_rack(&mut unseen, &placed).is_err() {
                        continue;
                    }
                    let mut tables = InferTables::new(&gc, &klv).unwrap();
                    let leaves = kept_leaves(
                        &mut tables,
                        &mut move_generator,
                        &board_snapshot,
                        &[],
                        &play,
                        0.0,
                        1,
                    )
                    .unwrap();
                    for (leave, _) in &leaves {
                        let mut held = leave.clone();
                        held.extend_from_slice(&placed);
                        assert!(held.len() <= 3, "{leave:?} {placed:?}");
                        let best = best_of(&held, &mut scorer);
                        assert_eq!(best.map(|(best, _)| best), Some(value), "{held:?}");
                        inferred += 1;
                    }
                }
            }
        }
        assert!(inferred > 0, "{inferred}");
        assert!(racks_checked > 0, "{racks_checked}");
        assert!(played > 0, "{played}");
        assert!(two_blank_plays > 0, "{two_blank_plays}");
    }

    #[inline]
    fn mid_board(game_config: &game_config::GameConfig, on_board: usize) -> Vec<u8> {
        let mut board_tiles = board_of(game_config, on_board);
        board_tiles[7 * 15 + 7] = board_tiles[2];
        board_tiles.copy_within(3..on_board, 2);
        board_tiles[on_board - 1] = 0;
        board_tiles
    }

    #[inline]
    fn valued_klv() -> klv::Klv<kwg::Node24> {
        klv::kbwg_from_bytes_alloc(klv::make_klv2(&[
            (&[0], 25.0),
            (&[1], 1.5),
            (&[1, 5], 3.25),
            (&[5], 2.0),
            (&[19], 8.0),
            (&[19, 19], 10.0),
            (&[19, 20], 4.5),
            (&[20], -0.5),
            (&[20, 20], -3.0),
            (&[21], -2.5),
            (&[24], 1.25),
        ]))
        .unwrap()
    }

    #[test]
    #[inline]
    fn a_seen_move_is_valued_as_the_generator_values_it() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = valued_klv();
        let tables = InferTables::new(&game_config, &klv).unwrap();
        let lat = &tables.lat;
        let num_letters = game_config.alphabet().len() as usize;
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mut scorer = play_scorer::PlayScorer::new();
        let empty = vec![0u8; 15 * 15];
        let mid = mid_board(&game_config, 79);
        let mut pool = game_config.tiles_off_board(&mid).unwrap();
        game_config.take_rack(&mut pool, &[26]).unwrap();
        let mut mid_racks = Vec::new();
        let cap = (0..=num_letters)
            .map(|t| pool[t..].iter().map(|&c| c as usize).sum())
            .collect::<Vec<usize>>();
        each_tally_of_size(
            &pool,
            &cap,
            0,
            game_config.rack_size() as usize,
            &mut vec![0u8; num_letters],
            &mut |tally| mid_racks.push(tiles_of(tally)),
        );
        let opening_racks = [
            vec![0, 1, 5, 19, 20, 20, 21],
            vec![0, 1, 1, 5, 5, 20, 20],
            vec![1, 5, 19, 19, 20, 21, 24],
        ];
        let (mut placements, mut exchanges) = (0usize, 0usize);
        for (board_tiles, racks) in [(&empty, &opening_racks[..]), (&mid, &mid_racks[..])] {
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let board_snapshot =
                movegen::BoardSnapshot::new(board_tiles, &game_config, &vocab_view, &klv);
            for rack in racks {
                let rack_tally = tally_of(num_letters, rack);
                for lean in [false, true] {
                    let params = movegen::GenMovesParams {
                        board_snapshot: &board_snapshot,
                        rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: 0,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    };
                    if lean {
                        move_generator.gen_moves_unfiltered_lean(&params).unwrap();
                    } else {
                        move_generator.gen_moves_unfiltered(&params).unwrap();
                    }
                    for valued in &move_generator.plays {
                        let mut placed = vec![0u8; num_letters];
                        let (exchanged, value) = move_tiles_and_value(
                            &mut scorer,
                            &board_snapshot,
                            &valued.play,
                            &mut placed,
                        )
                        .unwrap();
                        let kept = match (&valued.play, exchanged) {
                            (movegen::Play::Exchange { tiles }, Some(_)) => {
                                exchanges += 1;
                                less(&rack_tally, &tally_of(num_letters, tiles))
                            }
                            (movegen::Play::Place { .. }, None) => {
                                placements += 1;
                                less(&rack_tally, &placed)
                            }
                            _ => continue,
                        };
                        assert_eq!(
                            valued.equity.raw(),
                            value + tables.leave[lat.rank(&kept).unwrap() as usize],
                            "{lean} {rack:?}"
                        );
                    }
                }
            }
        }
        assert!(placements > 0 && exchanges > 0, "{placements} {exchanges}");
    }

    #[test]
    fn a_sort_in_steps_is_a_sort() {
        // by halves, then by a heap
        for len in (0..100u32).chain([255, 256, 257, 1000]) {
            let mut items = (0..len).map(|i| i * 37 % 41).collect::<Vec<_>>();
            let mut sorted = items.clone();
            sorted.sort_unstable();
            let mut at = 0;
            let mut parts = 1;
            while !sort_in_steps(&mut items, u32::cmp, (&mut at, &|| true)) {
                parts += 1;
                assert!(parts < 1000, "{len}");
            }
            // a list sorted in one step is told so then
            assert_eq!(parts == 1, len as usize <= PAUSE_AFTER, "{len} {parts}");
            assert_eq!(items, sorted);
        }
    }

    // an inference that pauses whenever it may, on tables another left
    // halfway, is the one made whole, bit for bit
    fn assert_in_steps<const LEAN: bool>(
        (game_config, snapshot): (
            &game_config::GameConfig,
            &movegen::BoardSnapshot<'_, kwg::Node24, kwg::Node24>,
        ),
        play: &movegen::Play,
        tables: &mut InferTables,
        which: &str,
    ) -> usize {
        let mut generator = movegen::KurniaMoveGenerator::new(game_config);
        let pause: Pause<'_> = &|| true;
        let mut infer = |tables: &mut InferTables, steps: Option<usize>| {
            let (mut leaves, mut carried) = (PackedLeaves::new(), Carried::default());
            let mut partway = Partway::begin();
            let mut taken = 0;
            loop {
                let done = kept_leaves_packed_impl::<LEAN, _, _, _>(
                    tables,
                    &mut generator,
                    snapshot,
                    &[26],
                    (play, Held::Any),
                    (
                        InferOptions {
                            fuzz: FUZZ,
                            threads: 1,
                            weigh_passes: true,
                        },
                        steps.map(|_| (&mut partway, pause)),
                    ),
                    (&mut leaves, Some(&mut carried)),
                )
                .unwrap();
                taken += 1;
                if done || steps.is_some_and(|most| taken == most) {
                    let leaves = (0..leaves.len())
                        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                        .collect::<Vec<_>>();
                    let weights = (carried.weights.iter().map(|w| w.to_bits())).collect::<Vec<_>>();
                    return (taken, (leaves, carried.pool, carried.size, weights));
                }
            }
        };
        let (_, whole) = infer(
            &mut InferTables::new(game_config, snapshot.klv).unwrap(),
            None,
        );
        assert!(!whole.0.is_empty(), "{which}");
        let (taken, stepped) = infer(tables, Some(usize::MAX));
        assert!(stepped == whole, "{which}");
        infer(tables, Some(taken / 2));
        taken
    }

    #[test]
    fn an_inference_in_steps_is_one_whole() {
        let kwg = tiny_kwg();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let (valued, empty) = (valued_klv(), klv::Klv::<kwg::Node24>::empty().unwrap());
        let place = |word: &[u8]| movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 6,
            word: word.into(),
            score: equity::Equity::ZERO,
        };
        for (rules, game_config) in [
            ("classic", game_config::make_english_game_config()),
            ("jumbled", game_config::make_jumbled_english_game_config()),
            ("joined", game_config::make_woadwage_english_game_config()),
        ] {
            let nothing = vec![0; game_config.board_layout().premiums().len()];
            let boards = [mid_board(&game_config, 78), mid_board(&game_config, 74)];
            for klv in [&valued, &empty] {
                let mut tables = InferTables::new(&game_config, klv).unwrap();
                for (i, (board, play)) in [
                    (&nothing, place(&[20, 5, 1, 20, 5, 1])),
                    (&boards[0], exchange_of(2)),
                    (&boards[1], exchange_of(3)),
                    (&boards[1], exchange_of(0)),
                    (&boards[1], place(&[20, 0])),
                ]
                .iter()
                .enumerate()
                {
                    let snapshot = movegen::BoardSnapshot::new(board, &game_config, &vocab, klv);
                    let which = format!("{rules}, play {i}, no leaves {}", klv.is_empty());
                    let on = (&game_config, &snapshot);
                    let steps = (
                        assert_in_steps::<true>(on, play, &mut tables, &which),
                        assert_in_steps::<false>(on, play, &mut tables, &which),
                    );
                    assert!(steps.0 > 10 && steps.1 > 10, "{which} {steps:?}");
                }
            }
        }
    }

    // an inference weighs each rack by its generated best and values the move
    // as the generator would, on a board that leaves a bag too small to
    // exchange with, or none
    #[test]
    #[inline]
    fn an_inference_late_in_a_game_values_moves_as_the_generator_does() {
        const FUZZ: f64 = 3.0;
        let kwg = std::sync::Arc::new(tiny_kwg());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let klv = valued_klv();
        let ta = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 6,
            word: [20, 0][..].into(),
            score: equity::Equity::ZERO,
        };
        for game_config in [
            game_config::make_english_game_config(),
            game_config::make_jumbled_english_game_config(),
        ] {
            let alphabet = game_config.alphabet();
            let rack_size = usize::from(game_config.rack_size());
            let mut tables = InferTables::new(&game_config, &klv).unwrap();
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            for on_board in [82, 84, 86, 87] {
                let board_tiles = mid_board(&game_config, on_board);
                let board_snapshot =
                    movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab, &klv);
                let pool = game_config.tiles_off_board(&board_tiles).unwrap();
                let bag_is_empty = pool.iter().map(|&n| usize::from(n)).sum::<usize>() <= 14;
                for play in [exchange_of(0), ta.clone()] {
                    let passed = matches!(play, movegen::Play::Exchange { .. });
                    let mut placed = vec![0; pool.len()];
                    let (_, score) = move_tiles_and_value(
                        &mut play_scorer::PlayScorer::new(),
                        &board_snapshot,
                        &play,
                        &mut placed,
                    )
                    .unwrap();
                    let left = less(&pool, &placed);
                    let mut drawn = vec![0; pool.len()];
                    let num_placed = usize::from(!passed);
                    fill_last(&left, &mut drawn, 0, rack_size - num_placed);
                    let mut racks = Vec::new();
                    loop {
                        let rack = (drawn.iter().zip(&placed))
                            .map(|(drawn, placed)| drawn + placed)
                            .collect::<Vec<u8>>();
                        let ways = (rack.iter().zip(&pool))
                            .map(|(&held, &unseen)| binom(unseen.into(), held.into()) as f64)
                            .product::<f64>();
                        let best = best_generated(
                            &mut move_generator,
                            &board_snapshot,
                            &rack,
                            &mut Vec::new(),
                            None,
                        )
                        .unwrap()
                        .unwrap();
                        let points = (0u8..)
                            .zip(&drawn)
                            .map(|(tile, &n)| i32::from(n) * i32::from(alphabet.score(tile)))
                            .sum::<i32>();
                        let kept = match bag_is_empty {
                            true => f64::from(-10 - 2 * points),
                            false => {
                                f64::from(klv.leave_value_from_tally(&drawn).raw())
                                    / f64::from(equity::SCALE)
                            }
                        };
                        let value = f64::from(score) / f64::from(equity::SCALE) + kept;
                        let gap = (best - value).max(0.0);
                        racks.push((tables.lat.rank_in_lattice(&drawn), gap, ways));
                        if !next_tally(&left, &mut drawn) {
                            break;
                        }
                    }
                    let least = racks
                        .iter()
                        .map(|&(_, gap, _)| gap)
                        .fold(f64::MAX, f64::min);
                    let mut plain = std::collections::BTreeMap::<u32, f64>::new();
                    for (kept, gap, ways) in racks {
                        *plain.entry(kept).or_default() += ways * ((least - gap) / FUZZ).exp();
                    }
                    let options = InferOptions {
                        fuzz: FUZZ,
                        threads: 1,
                        weigh_passes: true,
                    };
                    let leaves = kept_leaves_packed_lean(
                        &mut tables,
                        &mut move_generator,
                        &board_snapshot,
                        &[],
                        &play,
                        options,
                    )
                    .unwrap();
                    assert_eq!(leaves.len(), plain.len(), "{on_board} {passed}");
                    let told = leaves.weights.iter().sum::<f64>();
                    let all = plain.values().sum::<f64>();
                    for (i, weight) in leaves.weights.iter().enumerate() {
                        let mut tally = vec![0; pool.len()];
                        for &tile in leaves.leave(i) {
                            tally[usize::from(tile)] += 1;
                        }
                        let plain = plain[&tables.lat.rank_in_lattice(&tally)] / all;
                        assert!((weight / told - plain).abs() < 1e-9, "{on_board} {passed}");
                    }
                }
            }
        }
    }

    #[test]
    #[inline]
    fn an_inference_from_kept_tables_is_one_from_new_tables() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(tiny_kwg());
        let klv = valued_klv();
        let mut scorer = play_scorer::PlayScorer::new();
        let mid = mid_board(&game_config, 79);
        let wide = mid_board(&game_config, 74);
        let ta = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 6,
            word: [20, 0][..].into(),
            score: equity::Equity::ZERO,
        };
        let empty = vec![0u8; mid.len()];
        let six = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 5,
            word: [20, 5, 1, 20, 5, 1][..].into(),
            score: equity::Equity::ZERO,
        };
        let cases: [(&[u8], &[u8], &movegen::Play, bool); 10] = [
            (&empty, &[26], &six, false),
            (&mid, &[26], &ta, false),
            (&wide, &[26], &ta, false),
            (&mid, &[26], &exchange_of(2), true),
            (&mid, &[26], &exchange_of(0), false),
            (&wide, &[26], &exchange_of(3), false),
            (&mid, &[26], &ta, true),
            (&wide, &[26], &exchange_of(0), true),
            (&empty, &[26], &six, true),
            (&mid, &[26], &exchange_of(2), false),
        ];
        let (mut generated, mut sheeted) = (false, false);
        for &(board_tiles, watcher, play, _) in &cases {
            let mut pool = game_config.tiles_off_board(board_tiles).unwrap();
            game_config.take_rack(&mut pool, watcher).unwrap();
            let mut placed = vec![0u8; pool.len()];
            let (exchanged, _) = move_tiles_and_value(
                &mut scorer,
                &movegen::BoardSnapshot::new(
                    board_tiles,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                play,
                &mut placed,
            )
            .unwrap();
            let num_racks = match exchanged {
                Some(_) => count_tallies_of_size(&pool, game_config.rack_size() as usize),
                None => count_tallies_of_size(
                    &less(&pool, &placed),
                    game_config.rack_size() as usize
                        - placed.iter().map(|&c| c as usize).sum::<usize>(),
                ),
            };
            if generates_each_rack(
                &game_config,
                &crate::movegen::Vocab::bare(&kwg),
                board_tiles,
                num_racks,
                pool.iter().copied(),
                &mut Vec::new(),
            ) {
                generated = true;
            } else {
                sheeted = true;
            }
        }
        assert!(generated && sheeted);
        let infer =
            |tables: &mut InferTables,
             move_generator: &mut movegen::KurniaMoveGenerator,
             (board_tiles, watcher, play, lean): (&[u8], &[u8], &movegen::Play, bool)| {
                let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
                let board_snapshot =
                    movegen::BoardSnapshot::new(board_tiles, &game_config, &vocab_view, &klv);
                let options = InferOptions {
                    fuzz: FUZZ,
                    threads: 1,
                    weigh_passes: true,
                };
                let mut carried = Carried::default();
                let leaves = if lean {
                    kept_leaves_packed_lean(
                        tables,
                        move_generator,
                        &board_snapshot,
                        watcher,
                        play,
                        options,
                    )
                    .unwrap()
                } else {
                    let mut leaves = PackedLeaves::new();
                    kept_leaves_carried_into(
                        tables,
                        move_generator,
                        &board_snapshot,
                        watcher,
                        (play, Held::Any),
                        options,
                        (&mut leaves, Some(&mut carried)),
                    )
                    .unwrap();
                    leaves
                };
                (
                    (0..leaves.len())
                        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                        .collect::<Vec<_>>(),
                    carried.pool,
                    carried.size,
                    carried
                        .weights
                        .iter()
                        .map(|w| w.to_bits())
                        .collect::<Vec<_>>(),
                )
            };
        let mut kept_tables = InferTables::new(&game_config, &klv).unwrap();
        let mut kept_generator = movegen::KurniaMoveGenerator::new(&game_config);
        for _ in 0..2 {
            for (i, &case) in cases.iter().enumerate() {
                let mut tables = InferTables::new(&game_config, &klv).unwrap();
                let fresh = infer(
                    &mut tables,
                    &mut movegen::KurniaMoveGenerator::new(&game_config),
                    case,
                );
                assert!(!fresh.0.is_empty(), "{i}");
                assert_eq!(
                    infer(&mut kept_tables, &mut kept_generator, case),
                    fresh,
                    "{i}"
                );
            }
        }
    }
}
