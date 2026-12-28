// Copyright (C) 2020-2027 Andy Kurnia.

use super::{bites, census, equity, error, kwg, racks};

const MAX_LETTERS: usize = 64;

#[derive(Clone)]
pub struct DynamicLeavesRef<'a> {
    pub lat: &'a census::MultisetLattice,
    pub add: &'a census::AddTable,
    pub full_v: &'a [i32],
    pub min_keep: usize,
    pub take_kept: bool, // the last generation's values, on the same inputs
}

impl DynamicLeavesRef<'_> {
    #[inline(always)]
    pub fn draw_count(&self, keep_size: usize, pool_size: usize, bag_size: usize) -> usize {
        (self.lat.rack_size() - keep_size)
            .min(pool_size)
            .min(bag_size)
    }

    // the value of keeping kept_tally's kept_size tiles, from the tiles still
    // drawable (pool_size of them) and the bag: none when it keeps fewer than
    // min_keep, a letter past the lattice's, or more than its racks hold, or
    // when no draw can follow it
    #[inline(always)]
    pub fn value_of(
        &self,
        kept_tally: &[u8],
        kept_size: usize,
        live_pool: &[u8],
        pool_size: usize,
        bag_size: usize,
    ) -> Option<i32> {
        let num_letters = self.lat.num_letters();
        if kept_size < self.min_keep || kept_tally[num_letters..].iter().any(|&count| count != 0) {
            return None;
        }
        let s_ridx = self.lat.rank_in_lattice(&kept_tally[..num_letters]);
        if s_ridx == !0 {
            return None;
        }
        let draw = self.draw_count(kept_size, pool_size, bag_size);
        let dynamic = census::dynamic_leave_value(
            self.lat,
            self.add,
            self.full_v,
            live_pool,
            s_ridx as usize,
            draw,
        );
        (dynamic != census::UNPLAYABLE).then_some(dynamic.raw())
    }

    // the tables' addresses and full_v's length, and min_keep
    #[inline(always)]
    fn identity(&self) -> [usize; 5] {
        [
            std::ptr::from_ref(self.lat).addr(),
            std::ptr::from_ref(self.add).addr(),
            self.full_v.as_ptr().addr(),
            self.full_v.len(),
            self.min_keep,
        ]
    }
}

// the values apply_dynamic_leaves gave a rack's leaves and what they were
// found from, kept for a later call on the same to take
#[derive(Default)]
pub struct DynamicKept {
    tables: [usize; 5], // DynamicLeavesRef::identity
    pool: Vec<u8>,
    bag_size: usize,
    rack: Vec<(u8, u8)>, // each tile and its count
    before: Vec<i32>,
    after: Vec<i32>,
}

// copied field by field, a copy into a held value made in place
impl Clone for DynamicKept {
    fn clone(&self) -> Self {
        Self {
            tables: self.tables,
            pool: self.pool.clone(),
            bag_size: self.bag_size,
            rack: self.rack.clone(),
            before: self.before.clone(),
            after: self.after.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.tables = source.tables;
        self.pool.clone_from(&source.pool);
        self.bag_size = source.bag_size;
        self.rack.clone_from(&source.rack);
        self.before.clone_from(&source.before);
        self.after.clone_from(&source.after);
    }
}

#[derive(Clone)]
pub enum AdjustLeave {
    Identity,
    Scaled { scale: i32, denom: i32 },
}

impl AdjustLeave {
    #[inline(always)]
    pub fn apply(&self, leave_value: i32) -> error::Returns<i32> {
        match *self {
            AdjustLeave::Identity => Ok(leave_value),
            AdjustLeave::Scaled { scale, denom } => {
                let scaled = (i64::from(leave_value) * i64::from(scale))
                    .checked_div(i64::from(denom))
                    .ok_or("leave scale has a zero denominator")?;
                Ok(i32::try_from(scaled)?)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn check_for_klv<L: kwg::Node>(&self, klv: &Klv<L>) -> error::Returns<()> {
        if matches!(self, Self::Scaled { .. }) {
            let (low, high) = klv.leave_range();
            self.apply(low.raw())?;
            self.apply(high.raw())?;
        }
        Ok(())
    }

    #[inline(always)]
    fn apply_validated(&self, leave_value: i32) -> i32 {
        match *self {
            AdjustLeave::Identity => leave_value,
            AdjustLeave::Scaled { scale, denom } => {
                (i64::from(leave_value) * i64::from(scale) / i64::from(denom)) as i32
            }
        }
    }
}

// the lowest and highest of leaves, 0 among them
#[inline]
fn range_of(leaves: &[i32]) -> (i32, i32) {
    (leaves.iter()).fold((0, 0), |(lo, hi), &leave| (lo.min(leave), hi.max(leave)))
}

pub struct Klv<L: kwg::Node> {
    kwg: kwg::Kwg<L>,
    counts: Box<[u32]>,
    leaves: Box<[i32]>, // millipoints, converted from f32 at load time
    range: (i32, i32),
    racks: Option<Box<racks::RackTable>>, // full racks' setups, if given
}

// tables with matching graphs can share an index walk across different values.
#[derive(Clone)]
pub struct LeavePair<'a, L: kwg::Node> {
    tables: [&'a Klv<L>; 2],
    same_graph: bool,
}

impl<'a, L: kwg::Node> LeavePair<'a, L> {
    pub fn new(tables: [&'a Klv<L>; 2]) -> Self {
        let [first, second] = tables;
        let a = &first.kwg.0;
        let b = &second.kwg.0;
        let same_graph = std::ptr::eq(first, second)
            || (a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.tile() == b.tile()
                        && a.arc_index() == b.arc_index()
                        && a.accepts() == b.accepts()
                        && a.is_end() == b.is_end()
                }));
        Self { tables, same_graph }
    }

    #[inline(always)]
    pub fn table(&self, player: usize) -> &'a Klv<L> {
        self.tables[player]
    }

    #[inline(always)]
    pub fn ordered(self, player: usize) -> Self {
        Self {
            tables: [self.tables[player], self.tables[1 - player]],
            ..self
        }
    }

    pub fn same_values(self) -> bool {
        let [first, second] = self.tables;
        std::ptr::eq(first, second) || (self.same_graph && first.leaves == second.leaves)
    }

    #[inline(always)]
    pub(crate) fn same_graph(&self) -> bool {
        self.same_graph
    }
}

// an empty klv of each node layout, each made at its first use and kept (a
// census that reads no leaves walks one), or made again at the next use where
// it could not be made
#[derive(Default)]
pub struct EmptyKlvs {
    node22: Option<Klv<kwg::Node22>>,
    node24: Option<Klv<kwg::Node24>>,
}

impl EmptyKlvs {
    #[inline(always)]
    pub(crate) fn node22(&mut self) -> Option<&Klv<kwg::Node22>> {
        if self.node22.is_none() {
            self.node22 = Klv::try_empty();
        }
        self.node22.as_ref()
    }

    #[inline(always)]
    pub(crate) fn node24(&mut self) -> Option<&Klv<kwg::Node24>> {
        if self.node24.is_none() {
            self.node24 = Klv::try_empty();
        }
        self.node24.as_ref()
    }
}

// kwg::Node22
pub static EMPTY_KLV_BYTES: &[u8] = b"\x01\x00\x00\x00\x00\x00\x40\x00\x00\x00\x00\x00";

// a klv is the leaves' word graph (its node count, then its nodes), then the
// leaves' values (their count, then the values: each an f32 in a klv2, or an
// i16 counting 1/256 of a point in a klv), and nothing after them.
struct KlvParts<'a> {
    kwg_bytes: &'a [u8],
    lv_len: usize,
    values: &'a [u8],
    is_klv2: bool,
}

#[inline(always)]
fn split_klv(buf: &[u8]) -> error::Returns<KlvParts<'_>> {
    if buf.len() < 4 {
        return Err("klv is too short for its header".into());
    }
    let kwg_bytes = (kwg::read_le_u32(buf, 0) as usize)
        .checked_mul(4)
        .and_then(|kwg_bytes_len| buf[4..].get(..kwg_bytes_len))
        .ok_or("klv is too short for the kwg it declares")?;
    let rest = &buf[4 + kwg_bytes.len()..];
    if rest.len() < 4 {
        return Err("klv is too short for the kwg it declares".into());
    }
    let lv_len = kwg::read_le_u32(rest, 0) as usize;
    let values = &rest[4..];
    let is_klv2 = if lv_len.checked_mul(4) == Some(values.len()) {
        true
    } else if lv_len.checked_mul(2) == Some(values.len()) {
        false
    } else {
        return Err(format!(
            "klv has {} {} for its {lv_len} leave {}",
            values.len(),
            crate::text::plural(&values.len(), "byte", "bytes"),
            crate::text::plural(&lv_len, "value", "values")
        )
        .into());
    };
    Ok(KlvParts {
        kwg_bytes,
        lv_len,
        values,
        is_klv2,
    })
}

// a klv's leave graph rewritten in place from one layout to the other, as
// kwg::repack_in_place does a word graph's; its values stay as they are
#[inline(always)]
pub fn repack_in_place<Old: kwg::Node, New: kwg::Node>(buf: &mut [u8]) -> error::Returns<()> {
    let kwg_len = split_klv(buf)?.kwg_bytes.len();
    kwg::repack_in_place::<Old, New>(&mut buf[4..4 + kwg_len])
}

// a klv or klv2 file, whose leaves' graph is a kwg's, read into kbwg's layout,
// the one layout the engine works in
#[inline]
pub fn kbwg_from_bytes_alloc(buf: Vec<u8>) -> error::Returns<Klv<kwg::Node24>> {
    Klv::from_reader::<kwg::Node22>(buf.len(), |at, piece| {
        piece.copy_from_slice(&buf[at..at + piece.len()])
    })
}

// a leave's value as a leave file writes it: ryu's digits, the fewest that
// read back as this very number (a tie to the even one, as kwgc's printf takes
// it), as csv would write them, but never with an exponent: 8.34465e-7 is
// written 0.000000834465, as kwgc's read-klv writes it
#[inline]
pub fn value_text<F: ryu::Float>(value: F) -> String {
    let mut out = String::new();
    value_text_into(value, &mut out);
    out
}

// the same, written over out, whose memory is kept, so that a writer of one
// line a leave allocates nothing a line once out has grown
#[inline]
pub fn value_text_into<F: ryu::Float>(value: F, out: &mut String) {
    out.clear();
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format(value);
    let Some((mantissa, exponent)) = text.split_once('e') else {
        out.push_str(text);
        return;
    };
    let exponent = exponent.parse::<i32>().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(unsigned) => ("-", unsigned),
        None => ("", mantissa),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    // the digits, whole then fraction, from one place among them to another
    let digits = |out: &mut String, from: usize, to: usize| {
        let (w, f) = (whole.len(), fraction.len());
        out.push_str(&whole[from.min(w)..to.min(w)]);
        out.push_str(&fraction[from.clamp(w, w + f) - w..to.clamp(w, w + f) - w]);
    };
    let num_digits = whole.len() + fraction.len();
    // where the point falls among the digits
    let point = whole.len() as i32 + exponent;
    out.push_str(sign);
    if point <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', point.unsigned_abs() as usize));
        digits(out, 0, num_digits);
    } else if point as usize >= num_digits {
        digits(out, 0, num_digits);
        out.extend(std::iter::repeat_n('0', point as usize - num_digits));
        out.push_str(".0");
    } else {
        digits(out, 0, point as usize);
        out.push('.');
        digits(out, point as usize, num_digits);
    }
}

// a klv2 value as the millipoints a leave is kept in; one that is not a
// number, or too big for an i32 of them, is refused (`as` would make it 0 or
// the nearest end of i32), as buildlex refuses it in a leave file. The refusal
// names the kind of value, not the value: writing an f32 would build float
// formatting into the wasm, which never prints one otherwise.
#[inline(always)]
fn millipoints(i: usize, value: f32) -> error::Returns<i32> {
    match rounded(value) {
        Some(scaled) => Ok(scaled),
        None => Err(not_a_leave(i, value)),
    }
}

// the nearest millipoints, half away from zero as f64's round, which this
// equals for every f32, as an f64 holds each times the scale, and half more,
// exactly; none where an i32 cannot hold them
#[inline(always)]
fn rounded(value: f32) -> Option<i32> {
    let scaled = f64::from(value) * f64::from(equity::SCALE);
    let past = scaled + 0.5f64.copysign(scaled);
    (past > f64::from(i32::MIN) - 1.0 && past < -f64::from(i32::MIN)).then_some(past as i32)
}

#[cold]
fn not_a_leave(i: usize, value: f32) -> error::BoxAnyError {
    let kind = if value.is_nan() {
        "not a number"
    } else if value.is_infinite() {
        "an infinity"
    } else {
        "past an i32 of millipoints"
    };
    format!("klv's leave {i} has a value that is {kind}, which a leave cannot hold").into()
}

// the leaves' graph and its word counts, which also refuse a graph that loops;
// it must hold one leave for each value.
#[inline(always)]
fn load_leaves_graph<L: kwg::Node>(
    kwg_bytes: &[u8],
    lv_len: usize,
) -> error::Returns<(kwg::Kwg<L>, Box<[u32]>)> {
    let kwg = kwg::Kwg::<L>::from_bytes_alloc(kwg_bytes)?;
    let counts = kwg.count_words_alloc()?;
    check_leaves(&kwg, &counts, lv_len)?;
    Ok((kwg, counts))
}

// how far tally_leaves_from is: the lists it is in, from the graph's first
// (where each begins, the node it is at there, and the index of the list's
// first word), the tally of the nodes above, and whether it has just come back
// up to the last list's node
pub struct TallyLeaves {
    begun: bool,
    back: bool,
    lists: Vec<(i32, i32, u32)>,
    tally: Vec<u8>,
}

impl TallyLeaves {
    pub fn begin(num_tiles: usize) -> Self {
        Self {
            begun: false,
            back: false,
            lists: Vec::new(),
            tally: vec![0u8; num_tiles],
        }
    }
}

// how far read_on is: the leaves' graph, its nodes read and then its words
// counted, and the leaves' values
pub(crate) struct Reading<L: kwg::Node> {
    pub(crate) graph: kwg::Reading<L>,
    kwg: Option<kwg::Kwg<L>>,
    counts: Vec<u32>,
    counting: kwg::Counting,
    leaves: Option<Vec<i32>>,
    pub(crate) at: usize, // of the values' bytes
    range: (i32, i32),
}

impl<L: kwg::Node> Reading<L> {
    pub(crate) fn begin() -> Self {
        Self {
            graph: kwg::Reading::begin(),
            kwg: None,
            counts: Vec::new(),
            counting: Default::default(),
            leaves: None,
            at: 0,
            range: (0, 0),
        }
    }
}

// where a klv's parts are in its len bytes: its graph's length, how many
// values follow, where they begin, and whether each is a klv2's f32
fn parts_of(
    len: usize,
    read: &mut impl FnMut(usize, &mut [u8]),
) -> error::Returns<(usize, usize, usize, bool)> {
    let mut word = [0u8; 4];
    if len < 4 {
        return Err("klv is too short for its header".into());
    }
    read(0, &mut word);
    let kwg_bytes_len = (u32::from_le_bytes(word) as usize)
        .checked_mul(4)
        .filter(|&kwg_bytes_len| kwg_bytes_len <= len - 4)
        .ok_or("klv is too short for the kwg it declares")?;
    if len - 4 - kwg_bytes_len < 4 {
        return Err("klv is too short for the kwg it declares".into());
    }
    read(4 + kwg_bytes_len, &mut word);
    let lv_len = u32::from_le_bytes(word) as usize;
    let values_at = 8 + kwg_bytes_len;
    let values_len = len - values_at;
    let is_klv2 = if lv_len.checked_mul(4) == Some(values_len) {
        true
    } else if lv_len.checked_mul(2) == Some(values_len) {
        false
    } else {
        return Err(format!(
            "klv has {values_len} {} for its {lv_len} leave {}",
            crate::text::plural(&values_len, "byte", "bytes"),
            crate::text::plural(&lv_len, "value", "values")
        )
        .into());
    };
    Ok((kwg_bytes_len, lv_len, values_at, is_klv2))
}

// refused unless the graph holds a leave for each of the lv_len values
fn check_leaves<L: kwg::Node>(
    kwg: &kwg::Kwg<L>,
    counts: &[u32],
    lv_len: usize,
) -> error::Returns<()> {
    let root = kwg.node_in_run(0).arc_index();
    let num_leaves = if root != 0 { counts[root as usize] } else { 0 };
    if num_leaves as usize != lv_len {
        return Err(format!(
            "klv has {lv_len} leave {} for {num_leaves} {}",
            crate::text::plural(&lv_len, "value", "values"),
            crate::text::plural(&num_leaves, "leave", "leaves")
        )
        .into());
    }
    Ok(())
}

// the values in a piece of a klv2's bytes or a klv's, each made millipoints,
// after those in leaves; range made to hold them
#[inline(always)]
fn push_values(
    leaves: &mut Vec<i32>,
    piece: &[u8],
    is_klv2: bool,
    range: &mut (i32, i32),
) -> error::Returns<()> {
    let from = leaves.len();
    let (mut lo, mut hi) = *range;
    if is_klv2 {
        let values = piece.as_chunks::<4>().0;
        leaves.resize(from + values.len(), 0);
        for (i, (leave, value)) in (from..).zip(leaves[from..].iter_mut().zip(values)) {
            *leave = millipoints(i, f32::from_le_bytes(*value))?;
            (lo, hi) = (lo.min(*leave), hi.max(*leave));
        }
    } else {
        // a klv's i16 counts 1/256 of a point, kept as the nearest
        // millipoints, half away from zero as a klv2's f32 rounds
        let values = piece.as_chunks::<2>().0;
        leaves.resize(from + values.len(), 0);
        for (leave, value) in leaves[from..].iter_mut().zip(values) {
            let scaled = i32::from(i16::from_le_bytes(*value)) * equity::SCALE;
            *leave = (scaled + 128 * scaled.signum()) / 256;
            (lo, hi) = (lo.min(*leave), hi.max(*leave));
        }
    }
    *range = (lo, hi);
    Ok(())
}

impl<L: kwg::Node> Klv<L> {
    pub fn from_bytes_alloc(buf: &[u8]) -> error::Returns<Self> {
        Self::from_reader::<L>(buf.len(), |at, piece| {
            piece.copy_from_slice(&buf[at..at + piece.len()])
        })
    }

    // a klv or klv2 of len bytes whose leaves' graph is in Old's layout, read
    // whole as kwg::Kwg::from_reader reads a graph, each value made the
    // millipoints it is kept in: read(at, piece) fills piece with the file's
    // bytes from at on
    #[inline]
    pub fn from_reader<Old: kwg::Node>(
        len: usize,
        mut read: impl FnMut(usize, &mut [u8]),
    ) -> error::Returns<Self> {
        Self::from_pieces::<Old>(len, len, &mut read)
    }

    // from_reader, going on from where reading is till told to pause: the
    // table, once it is all read
    pub(crate) fn read_on<Old: kwg::Node>(
        len: usize,
        reading: &mut Reading<L>,
        read: &mut impl FnMut(usize, &mut [u8]),
        pause: Option<crate::infer::Pause<'_>>,
    ) -> error::Returns<Option<Self>> {
        let (kwg_bytes_len, lv_len, values_at, is_klv2) = parts_of(len, read)?;
        let kwg = match &mut reading.kwg {
            Some(kwg) => &*kwg,
            none => {
                let part = (4, kwg_bytes_len);
                match kwg::Kwg::read_on::<Old>(part, &mut reading.graph, read, pause)? {
                    Some(kwg) => {
                        reading.counts.try_reserve_exact(kwg.0.len())?;
                        reading.counts.resize(kwg.0.len(), 0);
                        &*none.insert(kwg)
                    }
                    None => return Ok(None),
                }
            }
        };
        let leaves = match &mut reading.leaves {
            Some(leaves) => leaves,
            none => {
                if !kwg.count_on(&mut reading.counts, &mut reading.counting, pause)? {
                    return Ok(None);
                }
                check_leaves(kwg, &reading.counts, lv_len)?;
                let mut leaves = Vec::new();
                leaves.try_reserve_exact(lv_len)?;
                none.insert(leaves)
            }
        };
        let values_len = len - values_at;
        let mut buf = [0u8; kwg::PIECE];
        while reading.at < values_len {
            let piece = &mut buf[..kwg::PIECE.min(values_len - reading.at)];
            read(values_at + reading.at, piece);
            crate::apart(|| push_values(leaves, piece, is_klv2, &mut reading.range))?;
            reading.at += piece.len();
            if pause.is_some_and(|pause| pause()) {
                return Ok(None);
            }
        }
        let leaves = std::mem::take(leaves).into_boxed_slice();
        Ok((reading.kwg.take()).map(|kwg| Klv {
            kwg,
            counts: std::mem::take(&mut reading.counts).into_boxed_slice(),
            range: reading.range,
            leaves,
            racks: None,
        }))
    }

    // the same in pieces of piece_len, a whole number of nodes; its parts and
    // their checks are split_klv's and load_leaves_graph's
    #[inline]
    fn from_pieces<Old: kwg::Node>(
        len: usize,
        piece_len: usize,
        read: &mut impl FnMut(usize, &mut [u8]),
    ) -> error::Returns<Self> {
        let (kwg_bytes_len, lv_len, values_at, is_klv2) = parts_of(len, read)?;
        let values_len = len - values_at;
        let kwg = kwg::Kwg::<L>::from_pieces::<Old>(4, kwg_bytes_len, piece_len, read)?;
        let counts = kwg.count_words_alloc()?;
        check_leaves(&kwg, &counts, lv_len)?;
        let mut leaves = kwg::with_room(lv_len).ok_or(crate::endgame::Refused)?;
        let mut buf = kwg::zeros(piece_len.min(values_len)).ok_or(crate::endgame::Refused)?;
        let mut at = 0;
        let mut range = (0, 0);
        while at < values_len {
            let piece = &mut buf[..piece_len.min(values_len - at)];
            read(values_at + at, piece);
            push_values(&mut leaves, piece, is_klv2, &mut range)?;
            at += piece.len();
        }
        Ok(Klv {
            kwg,
            counts,
            range,
            leaves: leaves.into_boxed_slice(),
            racks: None,
        })
    }

    // these leaves with every full rack's setup from them
    // (racks::RackTable::from_krt's), which a generation then reads for a full
    // rack in place of walking the leaves' graph
    #[inline]
    pub fn with_racks(self, racks: racks::RackTable) -> Self {
        Self {
            racks: Some(Box::new(racks)),
            ..self
        }
    }

    #[inline(always)]
    pub fn racks(&self) -> Option<&racks::RackTable> {
        self.racks.as_deref()
    }

    // the table of no leaves, its one node in this layout
    #[inline]
    pub fn empty() -> error::Returns<Self> {
        let node = L::pack(0, false, true, 0).ok_or("a layout without the empty node")?;
        let mut buf = [0u8; 12];
        buf[..4].copy_from_slice(&1u32.to_le_bytes());
        buf[4..8].copy_from_slice(&node.to_le_bytes());
        Self::from_bytes_alloc(&buf)
    }

    #[inline]
    pub fn held_bytes(&self) -> usize {
        self.kwg.0.capacity() * std::mem::size_of::<L>()
            + std::mem::size_of_val(&*self.counts)
            + std::mem::size_of_val(&*self.leaves)
    }

    // whether it reads as the table of no leaves: none listed and no table of
    // full racks
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty() && self.racks.is_none()
    }

    // empty's, or None where it found no room or the layout has no empty node
    #[inline]
    pub fn try_empty() -> Option<Self> {
        let node = L::new(L::pack(0, false, true, 0)?);
        let mut nodes = Vec::new();
        let mut counts = Vec::new();
        nodes.try_reserve_exact(2).ok()?;
        counts.try_reserve_exact(2).ok()?;
        nodes.extend([node; 2]);
        counts.extend([0u32; 2]);
        Some(Klv {
            kwg: kwg::Kwg(nodes),
            counts: counts.into_boxed_slice(),
            leaves: Box::new([]),
            range: (0, 0),
            racks: None,
        })
    }

    #[inline(always)]
    pub fn leave(&self, leave_idx: u32) -> equity::Equity {
        equity::Equity::new(self.leaves[leave_idx as usize])
    }

    #[inline]
    pub fn leave_range(&self) -> (equity::Equity, equity::Equity) {
        let (lo, hi) = self.range;
        (equity::Equity::new(lo), equity::Equity::new(hi))
    }

    // the largest tile on any node of its leaves' graph, found in one pass; a
    // reader that takes it once can check the table against any alphabet
    #[inline]
    pub fn max_tile(&self) -> Option<u8> {
        self.kwg.0.iter().map(|node| node.tile()).max()
    }

    #[inline]
    pub fn fits_alphabet(&self, alphabet_len: u8) -> bool {
        self.kwg.fits_alphabet(alphabet_len)
    }

    #[inline(always)]
    pub fn count(&self, i: i32) -> error::Returns<u32> {
        self.counts
            .get(usize::try_from(i)?)
            .copied()
            .ok_or_else(|| format!("node {i} is outside the leave counts").into())
    }

    #[inline(always)]
    pub fn kwg(&self, i: i32) -> error::Returns<L> {
        self.kwg.node(i).copied()
    }

    // the leaves' graph, and its word counts by node
    #[inline(always)]
    pub(crate) fn graph(&self) -> (&kwg::Kwg<L>, &[u32]) {
        (&self.kwg, &self.counts)
    }

    #[inline(always)]
    pub fn leave_value_from_tally(&self, rack_tally: &[u8]) -> equity::Equity {
        let leave_idx = self.kwg.get_word_index_of_counted(
            &self.counts,
            self.kwg.node_in_run(0).arc_index(),
            &mut (0u8..)
                .zip(rack_tally)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        if leave_idx == !0 {
            equity::Equity::ZERO
        } else {
            self.leave(leave_idx)
        }
    }

    pub(crate) fn has_ordered_leave_runs(&self) -> bool {
        self.kwg.runs_ascend()
    }

    // every leave leave_value_from_tally finds for a tally of num_tiles
    // letters, as that tally and its value, in one walk of the graph: a tally
    // not given here is one it values at 0
    #[inline]
    pub fn for_each_tally_leave(&self, num_tiles: usize, f: impl FnMut(&[u8], i32)) {
        self.for_each_tally_leave_up_to(num_tiles, usize::from(u8::MAX), f);
    }

    // the same, of at most max_len tiles, no more than a tally counts of one
    pub(crate) fn for_each_tally_leave_up_to(
        &self,
        num_tiles: usize,
        max_len: usize,
        mut f: impl FnMut(&[u8], i32),
    ) {
        self.for_each_tally_index_up_to(num_tiles, max_len, |tally, idx| {
            f(tally, self.leave(idx).raw())
        });
    }

    // for_each_tally_leave's leaves in its order, going on from walk, up to
    // this many more: whether every one is given. Not inlined, for a page's
    // first call
    #[inline(never)]
    pub fn tally_leaves_from(
        &self,
        walk: &mut TallyLeaves,
        mut more: usize,
        mut f: impl FnMut(&[u8], i32),
    ) -> bool {
        if !walk.begun {
            walk.begun = true;
            let root = self.kwg.node_in_run(0).arc_index();
            if root != 0 {
                walk.lists.push((root, root, 0));
            }
        }
        while let Some(&(q, p, base)) = walk.lists.last() {
            if more == 0 {
                return false;
            }
            let node = self.kwg.node_in_run(p);
            let tile = usize::from(node.tile());
            let least = match walk.lists.len().checked_sub(2) {
                Some(above) => usize::from(self.kwg.node_in_run(walk.lists[above].1).tile()),
                None => 0,
            };
            if !walk.back
                && tile >= least
                && tile < walk.tally.len()
                && !(q..p).any(|e| self.kwg.node_in_run(e).tile() == node.tile())
            {
                let idx = base + self.counts[q as usize] - self.counts[p as usize];
                walk.tally[tile] += 1;
                if node.accepts() {
                    more -= 1;
                    f(&walk.tally, self.leave(idx).raw());
                }
                if walk.lists.len() < usize::from(u8::MAX) && node.arc_index() != 0 {
                    let list = node.arc_index();
                    (walk.lists).push((list, list, idx + u32::from(node.accepts())));
                    continue;
                }
                walk.tally[tile] -= 1;
            } else if walk.back {
                walk.tally[tile] -= 1;
            }
            walk.back = node.is_end();
            if walk.back {
                walk.lists.pop();
            } else if let Some(list) = walk.lists.last_mut() {
                list.1 += 1;
            }
        }
        true
    }

    #[inline]
    pub fn revalued(&self, num_tiles: usize, mut value_of: impl FnMut(&[u8], i32) -> i32) -> Self {
        let mut leaves = self.leaves.clone();
        self.for_each_tally_index_up_to(num_tiles, usize::from(u8::MAX), |tally, idx| {
            leaves[idx as usize] = value_of(tally, self.leaves[idx as usize]);
        });
        Self {
            kwg: kwg::Kwg(self.kwg.0.clone()),
            counts: self.counts.clone(),
            range: range_of(&leaves),
            leaves,
            racks: None,
        }
    }

    fn for_each_tally_index_up_to(
        &self,
        num_tiles: usize,
        max_len: usize,
        mut f: impl FnMut(&[u8], u32),
    ) {
        struct Env<'a, L: kwg::Node, F: FnMut(&[u8], u32)> {
            klv: &'a Klv<L>,
            tally: Vec<u8>,
            f: F,
        }
        // the list at q, its first word at index base; a tile in order is one
        // at least min_tile, and the first of its tile in the list, as
        // get_word_index_of takes the first
        fn iter<L: kwg::Node, F: FnMut(&[u8], u32)>(
            env: &mut Env<'_, L, F>,
            q: i32,
            base: u32,
            min_tile: usize,
            remaining: usize,
        ) {
            let mut p = q;
            loop {
                let node = env.klv.kwg.node_in_run(p);
                let tile = node.tile() as usize;
                if tile >= min_tile
                    && tile < env.tally.len()
                    && !(q..p).any(|e| env.klv.kwg.node_in_run(e).tile() == node.tile())
                {
                    let idx = base + env.klv.counts[q as usize] - env.klv.counts[p as usize];
                    env.tally[tile] += 1;
                    if node.accepts() {
                        (env.f)(&env.tally, idx);
                    }
                    if remaining > 1 && node.arc_index() != 0 {
                        iter(
                            env,
                            node.arc_index(),
                            idx + u32::from(node.accepts()),
                            tile,
                            remaining - 1,
                        );
                    }
                    env.tally[tile] -= 1;
                }
                if node.is_end() {
                    break;
                }
                p += 1;
            }
        }
        let root = self.kwg.node_in_run(0).arc_index();
        if root != 0 && max_len != 0 {
            let mut env = Env {
                klv: self,
                tally: vec![0u8; num_tiles],
                f: &mut f,
            };
            iter(&mut env, root, 0, 0, max_len);
        }
    }
}

#[inline(always)]
pub fn read_leaves_alloc<L: kwg::Node>(buf: &[u8]) -> error::Returns<Vec<(bites::Bites, f32)>> {
    let KlvParts {
        kwg_bytes,
        lv_len,
        values: value_bytes,
        is_klv2,
    } = split_klv(buf)?;
    let (kwg, _) = load_leaves_graph::<L>(kwg_bytes, lv_len)?;
    let mut values = Vec::with_capacity(lv_len);
    if is_klv2 {
        for i in 0..lv_len {
            let value = f32::from_bits(kwg::read_le_u32(value_bytes, i * 4));
            // refused as a load refuses it, so what is read builds again
            millipoints(i, value)?;
            values.push(value);
        }
    } else {
        // klv holds each value as an i16 counting 1/256 of a point.
        for i in 0..lv_len {
            let value = kwg::read_le_u16(value_bytes, i * 2).cast_signed();
            values.push(f32::from(value) * (1.0 / 256.0));
        }
    }
    struct Env<'a, L: kwg::Node> {
        kwg: &'a kwg::Kwg<L>,
        values: &'a [f32],
        word: Vec<u8>,
        leaves: Vec<(bites::Bites, f32)>,
    }
    // the graph was counted: it does not loop, and holds one leave a value.
    // The nodes the word is of wait in a list, however long the word
    fn iter<L: kwg::Node>(env: &mut Env<'_, L>, mut p: i32) {
        let mut before = Vec::new();
        loop {
            let mut node = env.kwg.node_in_run(p);
            env.word.push(node.tile());
            if node.accepts() {
                let value = env.values[env.leaves.len()];
                env.leaves.push((env.word[..].into(), value));
            }
            if node.arc_index() != 0 {
                before.push(p);
                p = node.arc_index();
                continue;
            }
            env.word.pop();
            while node.is_end() {
                let Some(last) = before.pop() else {
                    return;
                };
                p = last;
                node = env.kwg.node_in_run(p);
                env.word.pop();
            }
            p += 1;
        }
    }
    let mut env = Env {
        kwg: &kwg,
        values: &values,
        word: Vec::new(),
        leaves: Vec::with_capacity(lv_len),
    };
    let root = kwg.node_in_run(0).arc_index();
    if root != 0 {
        iter(&mut env, root);
    }
    Ok(env.leaves)
}

#[derive(Clone)]
struct MultiLeavesDigit {
    count: u8,
    place_value: u32,
}

impl MultiLeavesDigit {
    const NONE: Self = Self {
        count: 0,
        place_value: 0,
    };
}

struct LeaveWalk {
    use_klv: bool,
    adjust_leave_value: AdjustLeave,
    dense_most: u32,
}

// example: EEHJTTU should make digits.len() == 27,
// [5]=(2,1), [8]=(1,3), [10]=(1,6), [20]=(2,12), [21]=(1,36),
// and the other elements are (0,0).
// unique_tiles == [5, 8, 10, 20, 21].
// leave_values.len() == 72.
// leave_values[num(E) * 1 + num(H) * 3 + num(J) * 6 + ...].
// num_playeds = [7, ..., 0] (number of tiles played, not kept)
// leave_values = [[], [E], [EE], [H], [EH], [EEH], ...]
// = [leave for exch 7, leave for exch 6 keep E, ... leave for pass].
pub struct MultiLeaves {
    unique_tiles: Vec<u8>, // sorted, unique, len() == rack_bits.count_ones()
    digits: Vec<MultiLeavesDigit>, // len() == rack_tally.len()
    leave_values: Vec<i32>, // typically 2**7, can be shorter when duplicates
    num_playeds: Vec<u8>,  // same length as leave_values
    dense_most: u32,       // the most leaves kept as a table
    bag_terms: Vec<i32>,   // by tiles played, each placement's bag term
    pattern: Option<u8>,   // the key in RACK_PATTERNS that gave the digits
    adjust: AdjustLeave,   // init's, for a leave read from the klv
    walked_kept: Vec<u8>,  // dynamic leaves kept, by unique_tiles' counts
    walked_values: Vec<i32>, // their values, in that order
}

// the most leaves a rack's tiles may have for them to be kept as a table, each
// read by its index; past it, each is walked from the klv when read. A table
// costs a walk of every leave and the bytes of each (LEAVE_BYTES), so a
// generator holding few bytes takes a smaller bound (with_dense_most)
pub const DENSE_LEAVES_MOST: u32 = 1 << 20;

// the bytes a table keeps for each leave: its value and the tiles played
pub const LEAVE_BYTES: usize = std::mem::size_of::<i32>() + std::mem::size_of::<u8>();

// the most tiles a rack holds for its pattern to be in RACK_PATTERNS: a rack
// table's most
const PATTERN_TILES: usize = racks::MAX_RACK_SIZE as usize;

// what a rack's pattern decides for its leaves. The pattern is the counts of
// the rack's kinds in order, kept as a bit at the last place of each kind's
// run in the rack (1|3|1|2 is 0b1011001). It gives each kind's multiplier in a
// leave's index (places; 1|3|1|2: 1, 2, 8, 16), the number of leaves (48), and
// each leave's tiles played by its index (RACK_PATTERNS.played)
struct Pattern {
    places: [u32; PATTERN_TILES],
    num_leaves: u32,
    played_start: u32,
}

// the leaves of every pattern of up to PATTERN_TILES tiles, the empty rack's
// included: a size's patterns are its compositions, whose leaves sum by the
// first kind's count
const fn pattern_leave_count() -> usize {
    let mut totals = [0; PATTERN_TILES + 1];
    totals[0] = 1;
    let mut count = 1;
    let mut size = 1;
    while size <= PATTERN_TILES {
        let mut first = 1;
        while first <= size {
            totals[size] += (first + 1) * totals[size - first];
            first += 1;
        }
        count += totals[size];
        size += 1;
    }
    count
}

struct Patterns {
    entries: [Pattern; 1 << PATTERN_TILES],
    played: [u8; pattern_leave_count()],
}

impl Patterns {
    #[inline(always)]
    fn get(&self, pattern: u8) -> &Pattern {
        &self.entries[pattern as usize]
    }

    // each leave's tiles played, by its index
    #[inline(always)]
    fn played(&self, pattern: &Pattern) -> &[u8] {
        let start = pattern.played_start as usize;
        &self.played[start..start + pattern.num_leaves as usize]
    }
}

static RACK_PATTERNS: Patterns = {
    let mut patterns = Patterns {
        entries: [const {
            Pattern {
                places: [0; PATTERN_TILES],
                num_leaves: 0,
                played_start: 0,
            }
        }; 1 << PATTERN_TILES],
        played: [0; pattern_leave_count()],
    };
    let mut start = 0;
    let mut gaps = 0usize;
    while gaps < patterns.entries.len() {
        let rack_size = if gaps == 0 {
            0
        } else {
            gaps.ilog2() as usize + 1
        };
        let pattern = &mut patterns.entries[gaps];
        pattern.played_start = start as u32;
        let mut counts = [0usize; PATTERN_TILES];
        let mut num_kinds = 0;
        let mut leaves = 1;
        let mut first = 0;
        let mut end = 1;
        while end <= rack_size {
            if gaps & (1 << (end - 1)) != 0 {
                counts[num_kinds] = end - first;
                pattern.places[num_kinds] = leaves as u32;
                leaves *= counts[num_kinds] + 1;
                num_kinds += 1;
                first = end;
            }
            end += 1;
        }
        pattern.num_leaves = leaves as u32;
        // a leave's index takes the first kind fastest
        let mut idx = 0;
        while idx < leaves {
            let mut rest = idx;
            let mut played = rack_size;
            let mut kind = 0;
            while kind < num_kinds {
                let radix = counts[kind] + 1;
                played -= rest % radix;
                rest /= radix;
                kind += 1;
            }
            patterns.played[start + idx] = played as u8;
            idx += 1;
        }
        start += leaves;
        gaps += 1;
    }
    assert!(start == patterns.played.len());
    patterns
};

impl Default for MultiLeaves {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MultiLeaves {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            unique_tiles: self.unique_tiles.clone(),
            digits: self.digits.clone(),
            leave_values: self.leave_values.clone(),
            num_playeds: self.num_playeds.clone(),
            dense_most: self.dense_most,
            bag_terms: self.bag_terms.clone(),
            pattern: self.pattern,
            adjust: self.adjust.clone(),
            walked_kept: self.walked_kept.clone(),
            walked_values: self.walked_values.clone(),
        }
    }

    #[inline(always)]
    fn clone_from(&mut self, source: &Self) {
        self.unique_tiles.clone_from(&source.unique_tiles);
        self.digits.clone_from(&source.digits);
        self.leave_values.clone_from(&source.leave_values);
        self.num_playeds.clone_from(&source.num_playeds);
        self.dense_most = source.dense_most;
        self.bag_terms.clone_from(&source.bag_terms);
        self.pattern = source.pattern;
        self.adjust.clone_from(&source.adjust);
        self.walked_kept.clone_from(&source.walked_kept);
        self.walked_values.clone_from(&source.walked_values);
    }
}

impl MultiLeaves {
    // emptied, each list's room let go, as a rack's init fills them again, but
    // for the digits', the same few for every rack
    pub(crate) fn shrink(&mut self) {
        self.unique_tiles.clear();
        self.unique_tiles.shrink_to_fit();
        self.digits.fill(MultiLeavesDigit::NONE);
        self.num_playeds.clear();
        self.num_playeds.shrink_to_fit();
        self.walked_kept.clear();
        self.walked_kept.shrink_to_fit();
        for list in [
            &mut self.leave_values,
            &mut self.bag_terms,
            &mut self.walked_values,
        ] {
            list.clear();
            list.shrink_to_fit();
        }
        self.pattern = None;
    }

    pub fn new() -> Self {
        Self::with_dense_most(DENSE_LEAVES_MOST)
    }

    // new's, with the digits of racks tallied by so many letters, which no
    // init then asks room for; none where there is none
    pub(crate) fn of_letters(letters: usize) -> Option<Self> {
        let mut leaves = Self::new();
        leaves.digits.try_reserve_exact(letters).ok()?;
        leaves.digits.resize(letters, MultiLeavesDigit::NONE);
        Some(leaves)
    }

    // keeping a rack's leaves as a table only when they number at most
    // dense_most
    pub fn with_dense_most(dense_most: u32) -> Self {
        Self {
            unique_tiles: Vec::new(),
            digits: Vec::new(),
            leave_values: Vec::new(),
            num_playeds: Vec::new(),
            dense_most,
            bag_terms: Vec::new(),
            pattern: None,
            adjust: AdjustLeave::Identity,
            walked_kept: Vec::new(),
            walked_values: Vec::new(),
        }
    }

    // whether a placement may have a bag term
    #[inline(always)]
    pub fn has_bag_terms(&self) -> bool {
        !self.bag_terms.is_empty()
    }

    // what a placement of num_played tiles adds for the bag it leaves
    #[inline(always)]
    pub fn bag_term(&self, num_played: usize) -> i32 {
        self.bag_terms.get(num_played).copied().unwrap_or(0)
    }

    // the bag term of the placement keeping rack_tally's tiles, for a leave
    // read from the klv rather than the table
    #[inline(always)]
    pub fn bag_term_of_kept(&self, rack_tally: &[u8]) -> i32 {
        if self.has_bag_terms() {
            self.bag_term_of_kept_counted(rack_tally)
        } else {
            0
        }
    }

    // out of the way of the generations with no term
    #[cold]
    fn bag_term_of_kept_counted(&self, rack_tally: &[u8]) -> i32 {
        let kept: usize = rack_tally.iter().map(|&c| c as usize).sum();
        self.bag_term((self.bag_terms.len() - 1).saturating_sub(kept))
    }

    // a leave read from the klv, adjusted as init adjusted the table's
    #[inline(always)]
    pub(crate) fn adjusted(&self, leave_value: i32) -> i32 {
        self.adjust.apply_validated(leave_value)
    }

    // a walked rack's leave: the dynamic value walk_dynamic_leaves kept for
    // it, else the klv's, adjusted
    #[inline(always)]
    pub(crate) fn walked_value<L: kwg::Node>(&self, klv: &Klv<L>, rack_tally: &[u8]) -> i32 {
        if !self.walked_values.is_empty()
            && let Some(value) = self.walked_dynamic_value(rack_tally)
        {
            return value;
        }
        self.adjusted(klv.leave_value_from_tally(rack_tally).raw())
    }

    fn walked_dynamic_value(&self, rack_tally: &[u8]) -> Option<i32> {
        let width = self.unique_tiles.len();
        let (mut low, mut high) = (0, self.walked_values.len());
        while low < high {
            let mid = low + (high - low) / 2;
            let kept = &self.walked_kept[mid * width..][..width];
            match (kept.iter().zip(&self.unique_tiles))
                .map(|(&count, &tile)| count.cmp(&rack_tally[tile as usize]))
                .find(|order| order.is_ne())
            {
                None => return Some(self.walked_values[mid]),
                Some(std::cmp::Ordering::Less) => low = mid + 1,
                Some(_) => high = mid,
            }
        }
        None
    }

    // every leave of a walked rack valued as apply_dynamic_leaves values a
    // table's (by dyn_ref where it gives a value, else by the klv, adjusted),
    // each count of tiles played's best into best_leave_values, and the
    // dynamic values kept for walked_value. A bound must cover every leave,
    // and a dynamic value comes from the lattice, not the klv's graph, so this
    // finds one value a leave, as the table does: only the table's room is
    // saved, the dynamic values kept being those of at most the lattice's
    // racks
    pub(crate) fn walk_dynamic_leaves<L: kwg::Node>(
        &mut self,
        klv: &Klv<L>,
        dyn_ref: &DynamicLeavesRef<'_>,
        live_pool: &[u8],
        bag_size: usize,
        rack_tally: &[u8],
        best_leave_values: &mut Vec<i32>,
    ) {
        struct Env<'a, L: kwg::Node> {
            klv: &'a Klv<L>,
            dyn_ref: &'a DynamicLeavesRef<'a>,
            live_pool: &'a [u8],
            pool_size: usize,
            bag_size: usize,
            adjust: &'a AdjustLeave,
            unique_tiles: &'a [u8],
            rack_tally: &'a [u8],
            kept_tally: [u8; MAX_LETTERS],
            num_kept: usize,
            num_tiles_on_rack: usize,
            best_leave_values: &'a mut [i32],
            walked_kept: &'a mut Vec<u8>,
            walked_values: &'a mut Vec<i32>,
        }
        // each leave keeping kept_tally's tiles and up to the rack's count of
        // each of unique_tiles[i..], in ascending order of those counts
        fn walk<L: kwg::Node>(env: &mut Env<'_, L>, i: usize) {
            let Some(&tile) = env.unique_tiles.get(i) else {
                let dynamic = env.dyn_ref.value_of(
                    &env.kept_tally,
                    env.num_kept,
                    env.live_pool,
                    env.pool_size,
                    env.bag_size,
                );
                let value = match dynamic {
                    Some(value) => {
                        (env.walked_kept)
                            .extend(env.unique_tiles.iter().map(|&t| env.kept_tally[t as usize]));
                        env.walked_values.push(value);
                        value
                    }
                    None => env.adjust.apply_validated(
                        (env.klv)
                            .leave_value_from_tally(&env.kept_tally[..env.rack_tally.len()])
                            .raw(),
                    ),
                };
                let best = &mut env.best_leave_values[env.num_tiles_on_rack - env.num_kept];
                *best = (*best).max(value);
                return;
            };
            for count in 0..=env.rack_tally[tile as usize] {
                env.kept_tally[tile as usize] = count;
                env.num_kept += usize::from(count);
                walk(env, i + 1);
                env.num_kept -= usize::from(count);
            }
            env.kept_tally[tile as usize] = 0;
        }
        let num_tiles_on_rack = rack_tally.iter().map(|&count| usize::from(count)).sum();
        best_leave_values.clear();
        best_leave_values.resize(num_tiles_on_rack + 1, i32::MIN);
        self.walked_kept.clear();
        self.walked_values.clear();
        walk(
            &mut Env {
                klv,
                dyn_ref,
                live_pool,
                pool_size: (live_pool[..dyn_ref.lat.num_letters()].iter())
                    .map(|&count| usize::from(count))
                    .sum(),
                bag_size,
                adjust: &self.adjust,
                unique_tiles: &self.unique_tiles,
                rack_tally,
                kept_tally: [0; MAX_LETTERS],
                num_kept: 0,
                num_tiles_on_rack,
                best_leave_values,
                walked_kept: &mut self.walked_kept,
                walked_values: &mut self.walked_values,
            },
            0,
        );
    }

    // each leave of the table with its placement's bag term added
    #[inline(always)]
    pub fn add_bag_terms(&mut self) {
        if !self.bag_terms.is_empty() {
            for (v, &num_played) in self.leave_values.iter_mut().zip(&self.num_playeds) {
                *v += self
                    .bag_terms
                    .get(num_played as usize)
                    .copied()
                    .unwrap_or(0);
            }
        }
    }

    // the most leaves a rack's tiles may have to be kept as a table, as made
    #[inline(always)]
    pub fn dense_most(&self) -> u32 {
        self.dense_most
    }

    // the rack's unique tiles and their digits (each its count and its place
    // value in the leave index, the place values its pattern's for a rack of
    // up to PATTERN_TILES tiles): whether the leaves are dense (no more than
    // dense_most of them), how many, and the rack's tiles
    #[inline(always)]
    fn set_digits(&mut self, rack_tally: &[u8], dense_most: u32) -> (bool, u32, u8) {
        // every digit none: the last rack's tiles' put back (the others are
        // none already), or all of them anew for an alphabet of another length
        for &tile in &self.unique_tiles {
            self.digits[tile as usize] = MultiLeavesDigit {
                count: 0,
                place_value: 0,
            };
        }
        self.unique_tiles.clear();
        self.walked_kept.clear();
        self.walked_values.clear();
        if self.digits.len() != rack_tally.len() {
            self.digits.clear();
            self.digits.resize(
                rack_tally.len(),
                MultiLeavesDigit {
                    count: 0,
                    place_value: 0,
                },
            );
        }
        let mut num_tiles_on_rack = 0u8;
        let mut gaps = 0u8;
        for (tile, &count) in (0u8..).zip(rack_tally.iter()) {
            if count != 0 {
                self.unique_tiles.push(tile);
                num_tiles_on_rack += count;
                if usize::from(num_tiles_on_rack) <= PATTERN_TILES {
                    gaps |= 1 << (num_tiles_on_rack - 1);
                }
            }
        }
        if usize::from(num_tiles_on_rack) <= PATTERN_TILES {
            let pattern = RACK_PATTERNS.get(gaps);
            if pattern.num_leaves <= dense_most {
                self.pattern = Some(gaps);
                for (&tile, &place_value) in self.unique_tiles.iter().zip(&pattern.places) {
                    let count = rack_tally[tile as usize];
                    self.digits[tile as usize] = MultiLeavesDigit { count, place_value };
                }
                return (true, pattern.num_leaves, num_tiles_on_rack);
            }
        }
        self.pattern = None;
        let mut place_value = 1u32;
        for &tile in &self.unique_tiles {
            let count = rack_tally[tile as usize];
            self.digits[tile as usize] = MultiLeavesDigit { count, place_value };
            match place_value.checked_mul(u32::from(count) + 1) {
                Some(v) if v <= dense_most => place_value = v,
                _ => return (false, place_value, num_tiles_on_rack),
            }
        }
        (true, place_value, num_tiles_on_rack)
    }

    // the table emptied: whether there is room for so many leaves
    #[inline(always)]
    pub(crate) fn empty_table(&mut self, leaves: usize) -> bool {
        self.leave_values.clear();
        self.num_playeds.clear();
        self.leave_values.try_reserve(leaves).is_ok()
            && self.num_playeds.try_reserve(leaves).is_ok()
    }

    // the rack's pattern, when its digits came from RACK_PATTERNS
    #[inline(always)]
    fn pattern(&self) -> Option<&'static Pattern> {
        self.pattern.map(|pattern| RACK_PATTERNS.get(pattern))
    }

    // the rack's digits alone, with no leaves: for a caller that reads no
    // leave value, as a raw generation. Each init takes the most leaves the
    // rack may have to be kept as a table (dense_most) and the rack's bag
    // terms by tiles played (index 0 must be 0: a pass or an exchange gets
    // none), empty for none
    #[inline(always)]
    pub fn init_digits(
        &mut self,
        rack_tally: &[u8],
        dense_most: u32,
        bag_terms: impl Iterator<Item = i32>,
    ) {
        self.bag_terms.clear();
        self.bag_terms.extend(bag_terms);
        self.adjust = AdjustLeave::Identity;
        self.set_digits(rack_tally, dense_most);
        self.leave_values.clear();
        self.num_playeds.clear();
    }

    // the rack's digits and leaves: each leave walked from the klv's graph
    // (none when not use_klv), adjusted
    #[inline(always)]
    pub fn init<L: kwg::Node>(
        &mut self,
        rack_tally: &[u8],
        klv: &Klv<L>,
        use_klv: bool,
        adjust_leave_value: AdjustLeave,
        dense_most: u32,
        bag_terms: impl Iterator<Item = i32>,
    ) -> error::Returns<()> {
        adjust_leave_value.check_for_klv(klv)?;
        self.init_validated(
            rack_tally,
            klv,
            use_klv,
            adjust_leave_value,
            dense_most,
            bag_terms,
        );
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn init_validated<L: kwg::Node>(
        &mut self,
        rack_tally: &[u8],
        klv: &Klv<L>,
        use_klv: bool,
        adjust_leave_value: AdjustLeave,
        dense_most: u32,
        bag_terms: impl Iterator<Item = i32>,
    ) {
        self.init_values::<true, false, _>(
            rack_tally,
            klv,
            LeaveWalk {
                use_klv,
                adjust_leave_value,
                dense_most,
            },
            bag_terms,
            None,
        );
    }

    #[inline(always)]
    pub(crate) fn init_for_rack_table<L: kwg::Node>(&mut self, rack_tally: &[u8], klv: &Klv<L>) {
        self.init_values::<false, false, _>(
            rack_tally,
            klv,
            LeaveWalk {
                use_klv: true,
                adjust_leave_value: AdjustLeave::Identity,
                dense_most: self.dense_most(),
            },
            std::iter::empty(),
            None,
        );
    }

    pub(crate) fn init_shared_graph<L: kwg::Node>(
        &mut self,
        rack_tally: &[u8],
        tables: LeavePair<'_, L>,
        values: &mut [Vec<i32>; 2],
        dense_most: u32,
    ) {
        assert!(tables.same_graph());
        self.init_values::<true, true, _>(
            rack_tally,
            tables.table(0),
            LeaveWalk {
                use_klv: true,
                adjust_leave_value: AdjustLeave::Identity,
                dense_most,
            },
            std::iter::empty(),
            Some((&tables.table(1).leaves, values)),
        );
    }

    #[inline(always)]
    fn init_values<const COUNT_PLAYED: bool, const PAIRED: bool, L: kwg::Node>(
        &mut self,
        rack_tally: &[u8],
        klv: &Klv<L>,
        LeaveWalk {
            use_klv,
            adjust_leave_value,
            dense_most,
        }: LeaveWalk,
        bag_terms: impl Iterator<Item = i32>,
        mut paired: Option<(&[i32], &mut [Vec<i32>; 2])>,
    ) {
        self.bag_terms.clear();
        self.bag_terms.extend(bag_terms);
        self.adjust.clone_from(&adjust_leave_value);
        let (dense, place_value, num_tiles_on_rack) = self.set_digits(rack_tally, dense_most);
        // a table with no room is none, each leave walked when read
        if self.empty_table(if dense { place_value as usize } else { 0 }) && dense {
            self.leave_values.resize(place_value as usize, 0);
            if let Some((_, values)) = &mut paired {
                for slot in values.iter_mut() {
                    slot.clear();
                    slot.resize(place_value as usize, 0);
                }
            }
            // the tiles played, by leave index: the rack's pattern's when it
            // has one, so the walk writes none
            let walk_counts_played = COUNT_PLAYED && self.pattern.is_none();
            if let (true, Some(pattern)) = (COUNT_PLAYED, self.pattern()) {
                self.num_playeds
                    .extend_from_slice(RACK_PATTERNS.played(pattern));
            } else if COUNT_PLAYED {
                self.num_playeds.resize(place_value as usize, 0xff);
                self.num_playeds[0] = num_tiles_on_rack;
            }
            struct Env<'a, L: kwg::Node> {
                klv: &'a Klv<L>,
                unique_tiles: &'a [u8],
                digits: &'a mut [MultiLeavesDigit],
                leave_values: &'a mut [i32],
                num_playeds: &'a mut [u8],
                paired: Option<(&'a [i32], &'a mut [Vec<i32>; 2])>,
            }
            fn precompute_leaves<const COUNT_PLAYED: bool, const PAIRED: bool, L: kwg::Node>(
                env: &mut Env<'_, L>,
                mut p: i32,
                mut idx: u32,
                leave_idx_offset: u32,
                unique_tile_idx_offset: u8,
                mut num_played: u8,
            ) {
                num_played = num_played.wrapping_sub(1);
                for unique_tile_idx in unique_tile_idx_offset as usize..env.unique_tiles.len() {
                    let tile = env.unique_tiles[unique_tile_idx];
                    let tile_usize = tile as usize;
                    if env.digits[tile_usize].count > 0 {
                        env.digits[tile_usize].count -= 1;
                        if p != 0 {
                            idx += env.klv.counts[p.cast_unsigned() as usize];
                            loop {
                                let node = env.klv.kwg.node_in_run(p);
                                if node.tile() >= tile {
                                    break;
                                }
                                if node.is_end() {
                                    p = 0;
                                    break;
                                }
                                p += 1;
                            }
                        }
                        let leave_idx = leave_idx_offset + env.digits[tile_usize].place_value;
                        if COUNT_PLAYED {
                            env.num_playeds[leave_idx as usize] = num_played;
                        }
                        let mut child = 0;
                        let mut child_idx = 0;
                        if p != 0 {
                            idx -= env.klv.counts[p.cast_unsigned() as usize];
                            let node = env.klv.kwg.node_in_run(p);
                            if node.tile() == tile {
                                if node.accepts() {
                                    let mut value = env.klv.leave(idx).raw();
                                    if PAIRED {
                                        let (other, values) = env.paired.as_mut().unwrap();
                                        let other = other[idx as usize];
                                        values[0][leave_idx as usize] = value;
                                        values[1][leave_idx as usize] = other;
                                        value = value.max(other);
                                    }
                                    env.leave_values[leave_idx as usize] = value;
                                }
                                child = node.arc_index();
                                child_idx = idx + u32::from(node.accepts());
                            }
                        }
                        precompute_leaves::<COUNT_PLAYED, PAIRED, _>(
                            env,
                            child,
                            child_idx,
                            leave_idx,
                            unique_tile_idx as u8,
                            num_played,
                        );
                        env.digits[tile_usize].count += 1;
                    }
                }
            }
            let env = &mut Env {
                klv,
                unique_tiles: &self.unique_tiles,
                digits: &mut self.digits,
                leave_values: &mut self.leave_values,
                num_playeds: &mut self.num_playeds,
                paired,
            };
            let root = if use_klv {
                klv.kwg.node_in_run(0).arc_index()
            } else {
                0
            };
            if walk_counts_played {
                precompute_leaves::<true, PAIRED, _>(env, root, 0, 0, 0, num_tiles_on_rack);
            } else {
                precompute_leaves::<false, PAIRED, _>(env, root, 0, 0, 0, num_tiles_on_rack);
            }

            if !matches!(adjust_leave_value, AdjustLeave::Identity) {
                self.leave_values
                    .iter_mut()
                    .for_each(|m| *m = adjust_leave_value.apply_validated(*m));
            }
        }
    }

    // init's with use_klv and no adjustment, for a rack whose leaves a rack
    // table holds (racks::RackTable::get's, native-endian i32s by leave index,
    // as init walked them): the digits as init makes them, the leaves as
    // given, and each leave index's tiles played, the rack's less those it
    // keeps
    #[inline(always)]
    pub fn init_from_leaves(
        &mut self,
        rack_tally: &[u8],
        leaves: &[u8],
        dense_most: u32,
        bag_terms: impl Iterator<Item = i32>,
    ) {
        self.init_from_saved_leaves::<true>(rack_tally, leaves, dense_most, bag_terms);
    }

    #[inline(always)]
    pub(crate) fn init_from_saved_leaves<const COUNT_PLAYED: bool>(
        &mut self,
        rack_tally: &[u8],
        leaves: &[u8],
        dense_most: u32,
        bag_terms: impl Iterator<Item = i32>,
    ) {
        self.bag_terms.clear();
        self.bag_terms.extend(bag_terms);
        self.adjust = AdjustLeave::Identity;
        let (dense, place_value, num_tiles_on_rack) = self.set_digits(rack_tally, dense_most);
        debug_assert!(dense && place_value as usize * 4 == leaves.len());
        self.leave_values.clear();
        self.leave_values.extend(
            leaves
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| i32::from_ne_bytes(*value)),
        );
        self.num_playeds.clear();
        if let (true, Some(pattern)) = (COUNT_PLAYED, self.pattern()) {
            self.num_playeds
                .extend_from_slice(RACK_PATTERNS.played(pattern));
        } else if COUNT_PLAYED {
            self.num_playeds
                .resize(self.leave_values.len(), num_tiles_on_rack);
            for &tile in &self.unique_tiles {
                let MultiLeavesDigit { count, place_value } = self.digits[tile as usize];
                let place_value = place_value as usize;
                for i in place_value..place_value * (count as usize + 1) {
                    self.num_playeds[i] = self.num_playeds[i - place_value] - 1;
                }
            }
        }
    }

    // use the larger leave as a bound for either table's move.
    pub(crate) fn bound_two_tables(&mut self, other: &Self, original: &mut Vec<i32>) {
        original.clear();
        original.extend_from_slice(&self.leave_values);
        for (value, &other_value) in self.leave_values.iter_mut().zip(&other.leave_values) {
            *value = (*value).max(other_value);
        }
    }

    // the leaves by leave index, as init made them
    #[inline(always)]
    pub fn leave_values(&self) -> &[i32] {
        &self.leave_values
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn num_playeds(&self) -> &[u8] {
        &self.num_playeds
    }

    #[inline(always)]
    pub fn init_endgame_leaves<AlphabetScore: Fn(u8) -> i8>(
        &mut self,
        alphabet_score: AlphabetScore,
        play_out_bonus: i32,
    ) {
        self.leave_values[0] = -10 * equity::SCALE;
        for &tile in &self.unique_tiles {
            let penalty = -2 * i32::from(alphabet_score(tile)) * equity::SCALE;
            let &MultiLeavesDigit { count, place_value } = &self.digits[tile as usize];
            for i in 0..place_value * u32::from(count) {
                self.leave_values[(i + place_value) as usize] =
                    self.leave_values[i as usize] + penalty;
            }
        }

        self.leave_values[0] = play_out_bonus;
    }

    #[inline(always)]
    pub fn extract_best_leave_values_from_klv<L: kwg::Node>(
        rack_tally: &mut [u8],
        klv: &Klv<L>,
        num_tiles_on_rack: u8,
        adjust_leave_value: AdjustLeave,
        best_leave_values: &mut Vec<i32>,
    ) -> error::Returns<()> {
        adjust_leave_value.check_for_klv(klv)?;
        Self::extract_best_validated(
            rack_tally,
            klv,
            num_tiles_on_rack,
            adjust_leave_value,
            best_leave_values,
        );
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn extract_best_validated<L: kwg::Node>(
        rack_tally: &mut [u8],
        klv: &Klv<L>,
        num_tiles_on_rack: u8,
        adjust_leave_value: AdjustLeave,
        best_leave_values: &mut Vec<i32>,
    ) {
        best_leave_values.clear();
        // with no leaves, every one of the rack's reads 0
        if klv.is_empty() {
            best_leave_values.resize(num_tiles_on_rack as usize + 1, 0);
            return;
        }
        best_leave_values.resize(num_tiles_on_rack as usize + 1, i32::MIN);
        // by the tiles kept, the leaves the klv does not hold, which read 0:
        // the rack's every leave of that size, less those the walk reads
        let mut unread = [0u64; u8::MAX as usize + 1];
        unread[0] = 1;
        let mut most = 0;
        for &count in rack_tally.iter() {
            most += usize::from(count);
            for kept in (1..=most).rev() {
                let first = kept.saturating_sub(usize::from(count));
                unread[kept] =
                    (unread[first..=kept].iter()).fold(0u64, |sum, &ways| sum.saturating_add(ways));
            }
        }
        struct Env<'a, L: kwg::Node> {
            klv: &'a Klv<L>,
            rack_tally: &'a mut [u8],
            best_leave_values: &'a mut [i32],
            unread: &'a mut [u64],
            num_tiles_on_rack: u8,
            num_kept: u8,
            adjust_leave_value: AdjustLeave,
        }

        // the list at q, its first leave at index base, as
        // for_each_tally_leave walks it: a leave's value read by its index
        // there, not looked up from the root again; a tile seen earlier in the
        // list is not taken again, as get_word_index_of takes the first
        fn traverse<L: kwg::Node>(env: &mut Env<'_, L>, q: i32, base: u32) {
            if q <= 0 {
                return;
            }
            let mut p = q;
            loop {
                let node = env.klv.kwg.node_in_run(p);
                let tile = node.tile();
                if (tile as usize) < env.rack_tally.len()
                    && env.rack_tally[tile as usize] > 0
                    && !(q..p).any(|e| env.klv.kwg.node_in_run(e).tile() == tile)
                {
                    let idx = base + env.klv.counts[q as usize] - env.klv.counts[p as usize];
                    env.rack_tally[tile as usize] -= 1;
                    env.num_kept += 1;
                    if node.accepts() {
                        // a table with a leave twice, in two orders, takes one
                        // more off than there are: the bound is then only
                        // loose
                        let unread = &mut env.unread[env.num_kept as usize];
                        *unread = unread.wrapping_sub(1);
                        let leave_val = env
                            .adjust_leave_value
                            .apply_validated(env.klv.leave(idx).raw());
                        let num_played = (env.num_tiles_on_rack - env.num_kept) as usize;
                        if num_played < env.best_leave_values.len()
                            && leave_val > env.best_leave_values[num_played]
                        {
                            env.best_leave_values[num_played] = leave_val;
                        }
                    }
                    traverse(env, node.arc_index(), idx + u32::from(node.accepts()));
                    env.num_kept -= 1;
                    env.rack_tally[tile as usize] += 1;
                }
                if node.is_end() {
                    break;
                }
                p += 1;
            }
        }
        traverse(
            &mut Env {
                klv,
                rack_tally,
                best_leave_values,
                unread: &mut unread,
                num_tiles_on_rack,
                num_kept: 0,
                adjust_leave_value,
            },
            klv.kwg.node_in_run(0).arc_index(),
            0,
        );

        for (v, &unread) in best_leave_values.iter_mut().rev().zip(&unread) {
            if unread != 0 {
                *v = (*v).max(0);
            }
        }
    }

    #[inline(always)]
    pub fn extract_raw_best_leave_values(&self, best_leave_values: &mut Vec<i32>) {
        best_leave_values.clear();
        best_leave_values.resize(self.num_playeds[0] as usize + 1, i32::MIN);
        // each count's best by max, not by a branch a leave
        for (&leave_value, &num_tiles_exchanged) in self.leave_values.iter().zip(&self.num_playeds)
        {
            let best = &mut best_leave_values[num_tiles_exchanged as usize];
            *best = (*best).max(leave_value);
        }
    }

    #[inline(always)]
    pub fn apply_dynamic_leaves(
        &mut self,
        dyn_ref: &DynamicLeavesRef<'_>,
        live_pool: &[u8],
        bag_size: usize,
    ) {
        if self.leave_values.is_empty() {
            return;
        }
        let num_letters = dyn_ref.lat.num_letters();
        let pool_size: usize = live_pool[..num_letters].iter().map(|&c| c as usize).sum();

        let mut s_tally = [0u8; MAX_LETTERS];
        for idx in 0..self.leave_values.len() {
            let mut s_size = 0usize;
            for &tile in &self.unique_tiles {
                let digit = &self.digits[tile as usize];
                let kept = (idx as u32 / digit.place_value) % (u32::from(digit.count) + 1);
                s_tally[tile as usize] = kept as u8;
                s_size += kept as usize;
            }
            if let Some(dynamic) =
                dyn_ref.value_of(&s_tally, s_size, live_pool, pool_size, bag_size)
            {
                self.leave_values[idx] = dynamic;
            }
        }
    }

    // apply_dynamic_leaves, keeping what it finds in kept; or, when dyn_ref
    // says to take them, what it gave when kept last saw the same rack,
    // leaves, pool, bag, and tables
    #[inline(always)]
    pub fn apply_dynamic_leaves_kept(
        &mut self,
        dyn_ref: &DynamicLeavesRef<'_>,
        live_pool: &[u8],
        bag_size: usize,
        kept: &mut DynamicKept,
    ) {
        let tables = dyn_ref.identity();
        let rack = self
            .unique_tiles
            .iter()
            .map(|&tile| (tile, self.digits[tile as usize].count));
        if dyn_ref.take_kept
            && kept.tables == tables
            && kept.pool == live_pool
            && kept.bag_size == bag_size
            && kept.before == self.leave_values
            && kept.rack.iter().copied().eq(rack.clone())
        {
            self.leave_values.copy_from_slice(&kept.after);
            return;
        }
        kept.tables = tables;
        kept.pool.clear();
        kept.pool.extend_from_slice(live_pool);
        kept.bag_size = bag_size;
        kept.rack.clear();
        kept.rack.extend(rack);
        kept.before.clone_from(&self.leave_values);
        self.apply_dynamic_leaves(dyn_ref, live_pool, bag_size);
        kept.after.clone_from(&self.leave_values);
    }

    #[inline(always)]
    pub fn kurnia_gen_exchange_moves_unconditionally<
        'a,
        FoundExchangeMove: FnMut(&[u8], equity::Equity),
    >(
        &self,
        found_exchange_move: FoundExchangeMove,
        rack_tally: &'a mut [u8],
        exchange_buffer: &'a mut Vec<u8>,
        max_vec_len: usize,
    ) {
        exchange_buffer.clear(); // should be no-op
        struct ExchangeEnv<'a, FoundExchangeMove: FnMut(&[u8], equity::Equity)> {
            multi_leaves: &'a MultiLeaves,
            found_exchange_move: FoundExchangeMove,
            rack_tally: &'a mut [u8],
            exchange_buffer: &'a mut Vec<u8>,
            max_vec_len: usize,
        }
        fn generate_exchanges<FoundExchangeMove: FnMut(&[u8], equity::Equity)>(
            env: &mut ExchangeEnv<'_, FoundExchangeMove>,
            unique_tile_idx_offset: u8,
            leave_idx: u32,
        ) {
            if !env.exchange_buffer.is_empty() {
                (env.found_exchange_move)(
                    env.exchange_buffer,
                    equity::Equity::new(env.multi_leaves.leave_values[leave_idx as usize]),
                );
            }
            if env.exchange_buffer.len() < env.max_vec_len {
                for unique_tile_idx in
                    unique_tile_idx_offset as usize..env.multi_leaves.unique_tiles.len()
                {
                    let tile = env.multi_leaves.unique_tiles[unique_tile_idx];
                    let tile_usize = tile as usize;
                    if env.rack_tally[tile_usize] > 0 {
                        env.rack_tally[tile_usize] -= 1;
                        env.exchange_buffer.push(tile);
                        generate_exchanges(
                            env,
                            unique_tile_idx as u8,
                            leave_idx - env.multi_leaves.digits[tile_usize].place_value,
                        );
                        env.exchange_buffer.pop();
                        env.rack_tally[tile_usize] += 1;
                    }
                }
            }
        }
        generate_exchanges(
            &mut ExchangeEnv {
                multi_leaves: self,
                found_exchange_move,
                rack_tally,
                exchange_buffer,
                max_vec_len,
            },
            0,
            self.pass_leave_idx(),
        );
    }

    #[inline(always)]
    pub fn is_dense(&self) -> bool {
        !self.leave_values.is_empty()
    }

    // each exchange, its leave valued by leave_value of the tiles kept
    #[inline(always)]
    pub(crate) fn gen_exchange_moves_of_len<
        'a,
        LeaveValue: Fn(&[u8]) -> equity::Equity,
        FoundExchangeMove: FnMut(&[u8], equity::Equity),
    >(
        leave_value: LeaveValue,
        found_exchange_move: FoundExchangeMove,
        rack_tally: &'a mut [u8],
        rack_tally_len: u8,
        exchange_buffer: &'a mut Vec<u8>,
        max_vec_len: usize,
    ) {
        exchange_buffer.clear();
        struct ExchangeEnv<
            'a,
            LeaveValue: Fn(&[u8]) -> equity::Equity,
            FoundExchangeMove: FnMut(&[u8], equity::Equity),
        > {
            rack_tally_len: u8,
            leave_value: LeaveValue,
            found_exchange_move: FoundExchangeMove,
            rack_tally: &'a mut [u8],
            exchange_buffer: &'a mut Vec<u8>,
            max_vec_len: usize,
        }
        fn generate_exchanges<
            LeaveValue: Fn(&[u8]) -> equity::Equity,
            FoundExchangeMove: FnMut(&[u8], equity::Equity),
        >(
            env: &mut ExchangeEnv<'_, LeaveValue, FoundExchangeMove>,
            tile_offset: u8,
        ) {
            if !env.exchange_buffer.is_empty() {
                let leave_value = (env.leave_value)(env.rack_tally);
                (env.found_exchange_move)(env.exchange_buffer, leave_value);
            }
            if env.exchange_buffer.len() < env.max_vec_len {
                for tile in tile_offset..env.rack_tally_len {
                    let tile_usize = tile as usize;
                    if env.rack_tally[tile_usize] > 0 {
                        env.rack_tally[tile_usize] -= 1;
                        env.exchange_buffer.push(tile);
                        generate_exchanges(env, tile);
                        env.exchange_buffer.pop();
                        env.rack_tally[tile_usize] += 1;
                    }
                }
            }
        }
        generate_exchanges(
            &mut ExchangeEnv {
                rack_tally_len,
                leave_value,
                found_exchange_move,
                rack_tally,
                exchange_buffer,
                max_vec_len,
            },
            0,
        );
    }

    #[inline(always)]
    pub fn pass_leave_idx(&self) -> u32 {
        if self.leave_values.is_empty() {
            0
        } else {
            self.leave_values.len() as u32 - 1
        }
    }

    // undefined behavior unless tile was init'ed.
    #[inline(always)]
    pub fn place_value(&self, tile: u8) -> u32 {
        self.digits[tile as usize].place_value
    }

    #[inline(always)]
    pub fn leave_value(&self, idx: u32) -> equity::Equity {
        if self.leave_values.is_empty() {
            equity::Equity::ZERO
        } else {
            equity::Equity::new(self.leave_values[idx as usize])
        }
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn make_klv2(leaves: &[(&[u8], f32)]) -> Vec<u8> {
    use super::build;
    let words = leaves
        .iter()
        .map(|&(tiles, _)| tiles.into())
        .collect::<Box<[bites::Bites]>>();
    let leaves_kwg = build::build(
        build::BuildContent::DawgOnly,
        build::BuildLayout::Wolges,
        build::BuildOrder::Sorted,
        &words,
    )
    .unwrap();
    let mut bin = Vec::new();
    bin.extend_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
    bin.extend_from_slice(&leaves_kwg);
    bin.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
    for &(_, value) in leaves {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    bin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pattern_gives_the_multipliers_and_tiles_played_its_counts_make() {
        // every rack of up to PATTERN_TILES tiles by its pattern: each kind's
        // multiplier is the product of the counts before it plus one, and each
        // leave's tiles played are the rack's less those its index keeps
        let klv = Klv::<kwg::Node24>::empty().unwrap();
        let mut leaves = MultiLeaves::new();
        for rack_size in 0..=PATTERN_TILES {
            for splits in 0..1usize << rack_size.saturating_sub(1) {
                let mut rack = [0u8; PATTERN_TILES];
                let mut tile = 0;
                for at in 0..rack_size {
                    rack[tile] += 1;
                    tile += usize::from(splits & (1 << at) != 0);
                }
                leaves
                    .init(
                        &rack,
                        &klv,
                        false,
                        AdjustLeave::Identity,
                        leaves.dense_most(),
                        std::iter::empty(),
                    )
                    .unwrap();
                assert!(leaves.pattern().is_some(), "{rack:?}");
                let mut place_value = 1;
                let mut kinds = Vec::new();
                for (tile, &count) in (0u8..).zip(&rack).filter(|&(_, &count)| count > 0) {
                    assert_eq!(leaves.place_value(tile), place_value, "{rack:?}");
                    kinds.push((u32::from(count) + 1, place_value));
                    place_value *= u32::from(count) + 1;
                }
                assert_eq!(
                    leaves.leave_values().len(),
                    place_value as usize,
                    "{rack:?}"
                );
                assert_eq!(leaves.num_playeds().len(), place_value as usize, "{rack:?}");
                for (idx, &played) in (0u32..).zip(leaves.num_playeds()) {
                    let kept = (kinds.iter())
                        .map(|&(radix, place)| idx / place % radix)
                        .sum::<u32>();
                    assert_eq!(u32::from(played) + kept, rack_size as u32, "{rack:?}");
                }
            }
        }
    }

    #[test]
    fn the_dense_walk_keeps_only_matching_leave_prefixes() {
        let klv = kbwg_from_bytes_alloc(make_klv2(&[(&[2, 3], 7.25)])).unwrap();
        let rack = [0, 1, 1, 1];
        let mut dense = MultiLeaves::new();
        dense
            .init(
                &rack,
                &klv,
                true,
                AdjustLeave::Identity,
                dense.dense_most(),
                std::iter::empty(),
            )
            .unwrap();
        for kept in [[0, 1, 0, 1], [0, 0, 1, 1]] {
            let idx = (1..kept.len())
                .map(|tile| u32::from(kept[tile]) * dense.place_value(tile as u8))
                .sum();
            assert_eq!(dense.leave_value(idx), klv.leave_value_from_tally(&kept));
        }
    }

    #[test]
    #[inline]
    fn read_leaves_alloc_pairs_each_value_with_its_own_leave() {
        let leaves: &[(&[u8], f32)] = &[
            (&[1], -1.25),
            (&[1, 2], 27.636),
            (&[1, 2, 2], 0.0),
            (&[2], 3.5),
        ];
        let got = read_leaves_alloc::<kwg::Node22>(&make_klv2(leaves)).unwrap();
        assert_eq!(got.len(), leaves.len());
        for (i, &(tiles, value)) in leaves.iter().enumerate() {
            assert_eq!(&got[i].0[..], tiles, "leave {i}");
            assert_eq!(got[i].1, value, "value {i}");
        }
    }

    #[test]
    #[inline]
    fn a_table_repacks_into_either_layout_with_its_leaves_and_values() {
        let leaves: &[(&[u8], f32)] = &[(&[1], -1.25), (&[1, 2], 27.636), (&[2], 3.5)];
        let bin = make_klv2(leaves);
        let mut repacked = bin.clone();
        repack_in_place::<kwg::Node22, kwg::Node24>(&mut repacked).unwrap();
        let got = read_leaves_alloc::<kwg::Node24>(&repacked).unwrap();
        for (i, &(tiles, value)) in leaves.iter().enumerate() {
            assert_eq!(&got[i].0[..], tiles, "leave {i}");
            assert_eq!(got[i].1, value, "value {i}");
        }
        repack_in_place::<kwg::Node24, kwg::Node22>(&mut repacked).unwrap();
        assert_eq!(repacked, bin);
    }

    #[test]
    #[inline]
    fn a_value_is_written_in_full_with_a_point() {
        assert_eq!(value_text(8.34465e-7f32), "0.000000834465");
        assert_eq!(value_text(-1.5e-5f32), "-0.000015");
        assert_eq!(value_text(100.0f32), "100.0");
        assert_eq!(value_text(-2.0254173f32), "-2.0254173");
        assert_eq!(value_text(0.0f32), "0.0");
        assert_eq!(value_text(2147483.5f32), "2147483.5");
        // exactly halfway between two shortest forms: the even one
        assert_eq!(value_text(5517.0f32 / 128.0), "43.101562");
        assert_eq!(value_text(1e16f64), "10000000000000000.0");
        assert_eq!(
            value_text(-3.4e38f32),
            "-340000000000000000000000000000000000000.0"
        );
        assert_eq!(value_text(0.1f64), "0.1");
        assert_eq!(value_text(-3.0f64), "-3.0");
        assert_eq!(value_text(f32::NAN), "NaN");
        assert_eq!(value_text(f32::NEG_INFINITY), "-inf");
        // each reads back as the same number
        for v in [
            8.34465e-7f32,
            27.360924,
            -2.0254173,
            1e-30,
            3.4e38,
            5517.0 / 128.0,
        ] {
            assert_eq!(value_text(v).parse::<f32>().unwrap(), v, "{v:e}");
        }
    }

    // the best leave of each count kept as the walk finds it (each leave's
    // value by its index in the walk) is the one a lookup of each kept tally
    // from the root finds, over racks of blanks, of repeated letters, and a
    // table that lacks some leaves
    #[test]
    #[inline]
    fn the_best_leaves_by_index_are_those_by_lookup() {
        use crate::kwg::Node;
        fn by_lookup(
            rack_tally: &mut [u8],
            klv: &Klv<kwg::Node24>,
            num_tiles_on_rack: u8,
            kept: &mut Vec<u8>,
            best: &mut [i32],
            p: i32,
        ) {
            if p <= 0 {
                return;
            }
            let mut p = p;
            loop {
                let node = klv.kwg(p).unwrap();
                let tile = node.tile() as usize;
                if tile < rack_tally.len() && rack_tally[tile] > 0 {
                    rack_tally[tile] -= 1;
                    kept[tile] += 1;
                    if node.accepts() {
                        let value = klv.leave_value_from_tally(kept).raw();
                        let played = num_tiles_on_rack as usize
                            - kept.iter().map(|&n| n as usize).sum::<usize>();
                        if played < best.len() && value > best[played] {
                            best[played] = value;
                        }
                    }
                    by_lookup(
                        rack_tally,
                        klv,
                        num_tiles_on_rack,
                        kept,
                        best,
                        node.arc_index(),
                    );
                    kept[tile] -= 1;
                    rack_tally[tile] += 1;
                }
                if node.is_end() {
                    break;
                }
                p += 1;
            }
        }
        let racks: [&[u8]; 6] = [
            &[1, 5, 9, 14, 18, 19, 20],
            &[0, 5, 9, 15, 18, 19, 20],
            &[0, 0, 1, 5, 12, 14, 19],
            &[5, 5, 5, 9, 9, 18, 20],
            &[1, 1, 2, 3, 3, 4, 26],
            &[17, 21, 9, 26, 24, 10, 11],
        ];
        // every sub-multiset of each rack up to 6 tiles, but none holding a C
        let mut leaves = Vec::<Vec<u8>>::new();
        for rack in racks {
            for mask in 1u32..(1 << rack.len()) {
                let mut leave = (0..rack.len())
                    .filter(|&i| mask & (1 << i) != 0)
                    .map(|i| rack[i])
                    .collect::<Vec<_>>();
                if leave.len() <= 6 && !leave.contains(&3) {
                    leave.sort_unstable();
                    leaves.push(leave);
                }
            }
        }
        leaves.sort_unstable();
        leaves.dedup();
        let valued = (leaves.iter())
            .map(|leave| {
                let v = leave
                    .iter()
                    .fold(7i32, |a, &t| (a * 31 + i32::from(t)) % 97);
                (&leave[..], (v - 40) as f32 / 4.0)
            })
            .collect::<Vec<_>>();
        let klv = kbwg_from_bytes_alloc(make_klv2(&valued)).unwrap();
        for rack in racks {
            let mut tally = vec![0u8; 27];
            for &tile in rack {
                tally[tile as usize] += 1;
            }
            let mut found = Vec::new();
            MultiLeaves::extract_best_leave_values_from_klv(
                &mut tally,
                &klv,
                rack.len() as u8,
                AdjustLeave::Identity,
                &mut found,
            )
            .unwrap();
            let mut want = vec![i32::MIN; rack.len() + 1];
            let mut kept = vec![0u8; 27];
            let root = klv.kwg.node_in_run(0).arc_index();
            by_lookup(
                &mut tally,
                &klv,
                rack.len() as u8,
                &mut kept,
                &mut want,
                root,
            );
            for v in &mut want {
                if *v == i32::MIN {
                    *v = 0;
                }
            }
            assert_eq!(found, want, "{rack:?}");
        }
    }

    #[test]
    #[inline]
    fn a_file_loads_into_kbwgs_layout() {
        let bin = make_klv2(&[(&[1], 1.0), (&[1, 2], 2.0), (&[2], 3.0)]);
        let klv = kbwg_from_bytes_alloc(bin.clone()).unwrap();
        assert_eq!(
            klv.leave_value_from_tally(&[0, 1, 1]).raw(),
            2 * equity::SCALE
        );
        let klv22 = Klv::<kwg::Node22>::from_bytes_alloc(&bin).unwrap();
        assert_eq!(klv.leave_range(), klv22.leave_range());
        assert_eq!(klv.max_tile(), klv22.max_tile());
        let empty = kbwg_from_bytes_alloc(EMPTY_KLV_BYTES.to_vec()).unwrap();
        assert_eq!(
            empty.leave_range(),
            (equity::Equity::new(0), equity::Equity::new(0))
        );
        assert_eq!(empty.leave_value_from_tally(&[0, 1, 1]).raw(), 0);
        // the empty table, made in either layout, is the file's
        let made = Klv::<kwg::Node24>::empty().unwrap();
        assert_eq!(
            made.leave_range(),
            (equity::Equity::new(0), equity::Equity::new(0))
        );
        assert_eq!(made.leave_value_from_tally(&[0, 1, 1]).raw(), 0);
        assert_eq!(made.max_tile(), empty.max_tile());
        use kwg::Node;
        let made22 = Klv::<kwg::Node22>::empty().unwrap();
        let file22 = Klv::<kwg::Node22>::from_bytes_alloc(EMPTY_KLV_BYTES).unwrap();
        assert_eq!(made22.kwg.0.len(), file22.kwg.0.len());
        for i in 0..made22.kwg.0.len() as i32 {
            let (a, b) = (made22.kwg(i).unwrap(), file22.kwg(i).unwrap());
            assert_eq!(
                (a.tile(), a.accepts(), a.is_end(), a.arc_index()),
                (b.tile(), b.accepts(), b.is_end(), b.arc_index()),
                "node {i}"
            );
        }
    }

    #[test]
    #[inline]
    fn a_value_is_kept_as_the_millipoints_its_f32_rounds_to() {
        // as an f32, 12.3455 is just under 12345.5 millipoints
        let klv = kbwg_from_bytes_alloc(make_klv2(&[(&[1], 12.3455), (&[2], -12.3455)])).unwrap();
        assert_eq!(klv.leave_value_from_tally(&[0, 1, 0]).raw(), 12345);
        assert_eq!(klv.leave_value_from_tally(&[0, 0, 1]).raw(), -12345);
    }

    #[test]
    #[inline]
    fn a_table_read_a_piece_at_a_time_holds_each_value_at_its_leave() {
        let leaves: &[(&[u8], f32)] = &[
            (&[1], -1.25),
            (&[1, 2], 27.636),
            (&[1, 2, 2], 0.0),
            (&[2], 3.5),
            (&[2, 3], 1e-3),
            (&[3], -0.5),
        ];
        let klv2 = make_klv2(leaves);
        // the same leaves with their values as a klv's i16s, 1/256 of a point
        let values_at = 8 + 4 * kwg::read_le_u32(&klv2, 0) as usize;
        let mut klv1 = klv2[..values_at].to_vec();
        for &(_, value) in leaves {
            klv1.extend_from_slice(&((value * 256.0).round() as i16).to_le_bytes());
        }
        for (bin, as_i16) in [(&klv2, false), (&klv1, true)] {
            for piece_len in [4, 8, 12, 20, bin.len()] {
                let mut read = |at: usize, piece: &mut [u8]| {
                    piece.copy_from_slice(&bin[at..at + piece.len()]);
                };
                let klv =
                    Klv::<kwg::Node24>::from_pieces::<kwg::Node22>(bin.len(), piece_len, &mut read)
                        .unwrap();
                let mut tally = [0u8; 4];
                for &(tiles, value) in leaves {
                    tally.fill(0);
                    for &tile in tiles {
                        tally[tile as usize] += 1;
                    }
                    let want = if as_i16 {
                        let held = f64::from((value * 256.0).round() as i16) / 256.0;
                        (held * f64::from(equity::SCALE)).round() as i32
                    } else {
                        (f64::from(value) * f64::from(equity::SCALE)).round() as i32
                    };
                    assert_eq!(
                        klv.leave_value_from_tally(&tally).raw(),
                        want,
                        "{tiles:?} in pieces of {piece_len}"
                    );
                }
            }
        }

        // a whole read's checks: cut short, or a value no leave can hold
        let mut read = |at: usize, piece: &mut [u8]| {
            piece.copy_from_slice(&klv2[at..at + piece.len()]);
        };
        let short = klv2.len() - 4;
        assert!(Klv::<kwg::Node24>::from_pieces::<kwg::Node22>(short, 8, &mut read).is_err());
        let mut nan = klv2.clone();
        let last = nan.len() - 4;
        nan[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        let mut read = |at: usize, piece: &mut [u8]| {
            piece.copy_from_slice(&nan[at..at + piece.len()]);
        };
        assert!(Klv::<kwg::Node24>::from_pieces::<kwg::Node22>(nan.len(), 8, &mut read).is_err());
    }

    #[test]
    #[inline]
    fn read_leaves_alloc_reads_an_empty_table() {
        assert!(
            read_leaves_alloc::<kwg::Node22>(EMPTY_KLV_BYTES)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    #[inline]
    fn read_leaves_alloc_rejects_a_table_that_fits_neither_width() {
        let mut bin = make_klv2(&[(&[1], 1.0), (&[2], 2.0)]);
        bin.truncate(bin.len() - 2);
        assert!(read_leaves_alloc::<kwg::Node22>(&bin).is_err());
    }

    #[test]
    #[inline]
    fn one_walk_of_the_leaves_fills_a_lattice_as_a_lookup_a_tally_does() {
        // a leave past the lattice's letters and one past its rack size among
        // them, which neither fill holds
        let bin = make_klv2(&[
            (&[0], 0.5),
            (&[0, 0, 1], -1.25),
            (&[1], 1.0),
            (&[1, 1], 4.0),
            (&[1, 2], 2.0),
            (&[1, 2, 3], 7.5),
            (&[2], 3.0),
            (&[2, 2, 2, 2], 9.0),
            (&[3, 4], 6.0),
            (&[4], -2.0),
        ]);
        let klv = Klv::<kwg::Node22>::from_bytes_alloc(&bin).unwrap();
        let lat = crate::census::MultisetLattice::new(4, 3).unwrap();
        let mut by_tally = vec![0i32; lat.len()];
        crate::census::fill_lattice_leaves(&lat, &mut by_tally, |tally| {
            klv.leave_value_from_tally(tally).raw()
        });
        let mut by_walk = vec![1i32; lat.len()];
        crate::census::fill_lattice_klv_leaves(&lat, &mut by_walk, &klv);
        assert_eq!(by_walk, by_tally);
        assert!(by_tally.iter().filter(|&&v| v != 0).count() == 7);
    }

    #[test]
    #[inline]
    fn a_klv_loads_only_with_one_value_for_each_leave() {
        let bin = make_klv2(&[(&[1], 1.0), (&[1, 2], 2.0), (&[2], 3.0)]);
        let klv = Klv::<kwg::Node22>::from_bytes_alloc(&bin).unwrap();
        assert_eq!(
            klv.leave_value_from_tally(&[0, 1, 1]).raw(),
            2 * equity::SCALE
        );

        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&[]).is_err());
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&bin[..4]).is_err());
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&bin[..8]).is_err());
        let mut long = bin.clone();
        long.push(0);
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&long).is_err());

        // two values for three leaves
        let lv_len_at = 4 + kwg::read_le_u32(&bin, 0) as usize * 4;
        let mut short = bin[..bin.len() - 4].to_vec();
        short[lv_len_at..lv_len_at + 4].copy_from_slice(&2u32.to_le_bytes());
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&short).is_err());
        // a graph too long for the file
        let mut cut = bin.clone();
        cut[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&cut).is_err());
    }

    #[test]
    #[inline]
    fn a_klv_refuses_a_value_no_leave_can_hold() {
        // i32::MAX millipoints is 2147483.647 points
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2200000.0,
            -2200000.0,
        ] {
            let bin = make_klv2(&[(&[1], 1.0), (&[2], bad)]);
            assert!(Klv::<kwg::Node22>::from_bytes_alloc(&bin).is_err(), "{bad}");
        }
        let bin = make_klv2(&[(&[1], 2100000.0), (&[2], -2100000.0)]);
        let klv = Klv::<kwg::Node22>::from_bytes_alloc(&bin).unwrap();
        assert_eq!(
            klv.leave_range(),
            (
                equity::Equity::new(-2100000000),
                equity::Equity::new(2100000000)
            )
        );

        // read_leaves_alloc refuses the same, and hands the rest on as they
        // are
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2200000.0] {
            let bin = make_klv2(&[(&[1], 1.0), (&[2], bad)]);
            assert!(read_leaves_alloc::<kwg::Node22>(&bin).is_err(), "{bad}");
        }
        let bin = make_klv2(&[(&[1], 2147483.5)]);
        assert_eq!(
            read_leaves_alloc::<kwg::Node22>(&bin).unwrap()[0].1,
            2147483.5
        );
    }

    #[test]
    #[inline]
    fn a_klv_whose_leaves_loop_is_an_error() {
        let bin = make_klv2(&[(&[1], 1.0), (&[1, 2], 2.0), (&[2], 3.0)]);
        // the first tile of the leaves leads back to the run it starts
        let root = kwg::read_le_u32(&bin, 4) & 0x3fffff;
        let at = 4 + root as usize * 4;
        let mut looping = bin.clone();
        looping[at..at + 4]
            .copy_from_slice(&((kwg::read_le_u32(&bin, at) & !0x3fffff) | root).to_le_bytes());
        assert!(Klv::<kwg::Node22>::from_bytes_alloc(&looping).is_err());
        assert!(read_leaves_alloc::<kwg::Node22>(&looping).is_err());
    }

    #[inline]
    fn binom(n: u64, k: u64) -> u64 {
        if k > n {
            return 0;
        }
        let k = k.min(n - k);
        let mut num = 1u128;
        let mut den = 1u128;
        for i in 0..k {
            num *= u128::from(n - i);
            den *= u128::from(i + 1);
        }
        (num / den) as u64
    }

    #[test]
    #[inline]
    fn apply_dynamic_leaves_matches_brute() {
        let num_letters = 3usize;
        let rack_size = 3usize;
        let lat = census::MultisetLattice::new(num_letters, rack_size).unwrap();
        let add = census::AddTable::new(&lat, false).unwrap();

        let mut full_v = vec![0i32; lat.len()];
        for (idx, slot) in full_v.iter_mut().enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            *slot = h.rem_euclid(20000) - 5000;
        }

        let statics: Vec<i32> = (0..6i32).map(|i| -100 - i).collect();
        let mut ml = MultiLeaves {
            unique_tiles: vec![0u8, 1u8],
            digits: vec![
                MultiLeavesDigit {
                    count: 2,
                    place_value: 1,
                },
                MultiLeavesDigit {
                    count: 1,
                    place_value: 3,
                },
                MultiLeavesDigit {
                    count: 0,
                    place_value: 0,
                },
            ],
            leave_values: statics.clone(),
            num_playeds: vec![3, 2, 1, 2, 1, 0],
            dense_most: DENSE_LEAVES_MOST,
            bag_terms: Vec::new(),
            pattern: None,
            adjust: AdjustLeave::Identity,
            walked_kept: Vec::new(),
            walked_values: Vec::new(),
        };

        let live_pool = [2u8, 2u8, 1u8]; // A, B, C still drawable
        let min_keep = 1usize;
        let replacing = DynamicLeavesRef {
            lat: &lat,
            add: &add,
            full_v: &full_v,
            min_keep,
            take_kept: false,
        };
        let bag_size = 5usize;
        ml.apply_dynamic_leaves(&replacing, &live_pool, bag_size);

        for (idx, &static_v) in statics.iter().enumerate() {
            let kept_a = (idx as u32 % 3) as u8;
            let kept_b = (idx as u32 / 3) as u8;
            let s_size = (kept_a + kept_b) as usize;
            if s_size < min_keep {
                assert_eq!(
                    ml.leave_values[idx], static_v,
                    "idx {idx} should stay static"
                );
                continue;
            }
            let draw = rack_size - s_size;

            let mut num = 0f64;
            let mut den = 0f64;
            for da in 0..=live_pool[0] {
                for db in 0..=live_pool[1] {
                    for dc in 0..=live_pool[2] {
                        if (da + db + dc) as usize != draw {
                            continue;
                        }
                        let ways = binom(u64::from(live_pool[0]), u64::from(da))
                            * binom(u64::from(live_pool[1]), u64::from(db))
                            * binom(u64::from(live_pool[2]), u64::from(dc));
                        if ways == 0 {
                            continue;
                        }
                        let r = [kept_a + da, kept_b + db, dc];
                        let ri = lat.rank(&r).unwrap() as usize;
                        num += ways as f64 * f64::from(full_v[ri]);
                        den += ways as f64;
                    }
                }
            }
            let want = (num / den) as i32;
            assert_eq!(
                ml.leave_values[idx], want,
                "idx {idx} (keep {kept_a}A {kept_b}B)"
            );
        }

        let empty_ridx = lat.rank(&[0u8, 0, 0]).unwrap() as usize;
        assert_eq!(
            census::dynamic_leave_value(&lat, &add, &full_v, &[0u8, 0, 0], empty_ridx, 3),
            census::UNPLAYABLE,
        );

        let mut short_bag = MultiLeaves {
            unique_tiles: ml.unique_tiles.clone(),
            digits: ml.digits.clone(),
            leave_values: statics.clone(),
            num_playeds: ml.num_playeds.clone(),
            dense_most: DENSE_LEAVES_MOST,
            bag_terms: Vec::new(),
            pattern: None,
            adjust: AdjustLeave::Identity,
            walked_kept: Vec::new(),
            walked_values: Vec::new(),
        };
        short_bag.apply_dynamic_leaves(&replacing, &live_pool, 1);
        let keep_one_a = 1usize; // idx = keptA + 3 * keptB
        let (mut num, mut den) = (0f64, 0f64);
        for (t, &avail) in live_pool.iter().enumerate() {
            if avail == 0 {
                continue;
            }
            let mut r = [1u8, 0, 0];
            r[t] += 1;
            num += f64::from(avail) * f64::from(full_v[lat.rank(&r).unwrap() as usize]);
            den += f64::from(avail);
        }
        assert_eq!(
            short_bag.leave_values[keep_one_a],
            (num / den) as i32,
            "one tile in the bag draws one tile, not two"
        );
    }

    #[test]
    #[inline]
    fn apply_dynamic_leaves_kept_finds_a_rack_once() {
        let lat = census::MultisetLattice::new(3, 3).unwrap();
        let add = census::AddTable::new(&lat, false).unwrap();
        let mut full_v = vec![0i32; lat.len()];
        for (idx, slot) in full_v.iter_mut().enumerate() {
            let h = (idx as i32).wrapping_mul(2654435761u32 as i32);
            *slot = h.rem_euclid(20000) - 5000;
        }
        let ml = MultiLeaves {
            unique_tiles: vec![0u8, 1u8],
            digits: vec![
                MultiLeavesDigit {
                    count: 2,
                    place_value: 1,
                },
                MultiLeavesDigit {
                    count: 1,
                    place_value: 3,
                },
                MultiLeavesDigit {
                    count: 0,
                    place_value: 0,
                },
            ],
            leave_values: (0..6i32).map(|i| -100 - i).collect(),
            num_playeds: vec![3, 2, 1, 2, 1, 0],
            dense_most: DENSE_LEAVES_MOST,
            bag_terms: Vec::new(),
            pattern: None,
            adjust: AdjustLeave::Identity,
            walked_kept: Vec::new(),
            walked_values: Vec::new(),
        };
        let dyn_ref = DynamicLeavesRef {
            lat: &lat,
            add: &add,
            full_v: &full_v,
            min_keep: 1,
            take_kept: false,
        };
        let taking = DynamicLeavesRef {
            lat: &lat,
            add: &add,
            full_v: &full_v,
            min_keep: 1,
            take_kept: true,
        };
        let live_pool = [2u8, 2u8, 1u8];
        let applied = |bag_size: usize| {
            let mut fresh = ml.clone();
            fresh.apply_dynamic_leaves(&dyn_ref, &live_pool, bag_size);
            fresh.leave_values
        };
        let mut kept = DynamicKept::default();
        let mut first = ml.clone();
        first.apply_dynamic_leaves_kept(&dyn_ref, &live_pool, 5, &mut kept);
        assert_eq!(first.leave_values, applied(5));
        // the same again takes the kept values when told to, marked here to
        // show it
        kept.after.iter_mut().for_each(|value| *value += 1);
        let mut again = ml.clone();
        again.apply_dynamic_leaves_kept(&taking, &live_pool, 5, &mut kept);
        assert_eq!(again.leave_values, kept.after);
        // and finds them anew when not told to, keeping what it finds
        let mut untold = ml.clone();
        untold.apply_dynamic_leaves_kept(&dyn_ref, &live_pool, 5, &mut kept);
        assert_eq!(untold.leave_values, applied(5));
        assert_eq!(kept.after, applied(5));
        // another bag finds them anew
        let mut other = ml.clone();
        other.apply_dynamic_leaves_kept(&taking, &live_pool, 1, &mut kept);
        assert_eq!(other.leave_values, applied(1));
    }

    #[test]
    #[inline]
    fn a_leave_with_a_letter_past_the_lattice_keeps_its_value() {
        // racks of 2 tiles of letters 0 and 1; the rack holds letter 1 and two
        // of letter 2: only the leaves with no letter 2 are dynamic
        let lat = census::MultisetLattice::new(2, 2).unwrap();
        let add = census::AddTable::new(&lat, false).unwrap();
        let full_v = (0..lat.len() as i32)
            .map(|i| 1000 * i - 2000)
            .collect::<Vec<_>>();
        let statics = (0..6i32).map(|i| -100 - i).collect::<Vec<_>>();
        let mut ml = MultiLeaves {
            unique_tiles: vec![1u8, 2u8],
            digits: vec![
                MultiLeavesDigit {
                    count: 0,
                    place_value: 0,
                },
                MultiLeavesDigit {
                    count: 1,
                    place_value: 1,
                },
                MultiLeavesDigit {
                    count: 2,
                    place_value: 2,
                },
            ],
            leave_values: statics.clone(),
            num_playeds: vec![3, 2, 2, 1, 1, 0],
            dense_most: DENSE_LEAVES_MOST,
            bag_terms: Vec::new(),
            pattern: None,
            adjust: AdjustLeave::Identity,
            walked_kept: Vec::new(),
            walked_values: Vec::new(),
        };
        let live_pool = [3u8, 2u8];
        let dyn_ref = DynamicLeavesRef {
            lat: &lat,
            add: &add,
            full_v: &full_v,
            min_keep: 0,
            take_kept: false,
        };
        ml.apply_dynamic_leaves(&dyn_ref, &live_pool, 5);
        let dynamic = |kept: &[u8], draw: usize| {
            let ridx = lat.rank(kept).unwrap() as usize;
            census::dynamic_leave_value(&lat, &add, &full_v, &live_pool, ridx, draw).raw()
        };
        assert_eq!(
            ml.leave_values[..2],
            [dynamic(&[0, 0], 2), dynamic(&[0, 1], 1)]
        );
        assert_eq!(ml.leave_values[2..], statics[2..]);
    }

    #[test]
    fn shared_leave_indices_match_separate_lookups() {
        let first =
            kbwg_from_bytes_alloc(make_klv2(&[(&[1], -1.5), (&[1, 3], 8.0), (&[3], 6.0)])).unwrap();
        let second =
            kbwg_from_bytes_alloc(make_klv2(&[(&[1], -8.0), (&[1, 3], 2.5), (&[3], 9.0)])).unwrap();
        let rack = [1, 2, 3, 4, 5];
        let mut leaves = MultiLeaves::new();
        let mut values = [Vec::new(), Vec::new()];
        leaves.init_shared_graph(
            &rack,
            LeavePair::new([&first, &second]),
            &mut values,
            leaves.dense_most(),
        );

        let mut separate = MultiLeaves::new();
        for (table, values) in [&first, &second].into_iter().zip(&values) {
            separate
                .init(
                    &rack,
                    table,
                    true,
                    AdjustLeave::Identity,
                    separate.dense_most(),
                    std::iter::empty(),
                )
                .unwrap();
            assert_eq!(values, separate.leave_values());
        }
        for ((&bound, &first), &second) in
            leaves.leave_values().iter().zip(&values[0]).zip(&values[1])
        {
            assert_eq!(bound, first.max(second));
        }
    }

    #[test]
    #[inline]
    fn a_klv_knows_its_lowest_and_highest_leave() {
        let empty = Klv::<kwg::Node22>::from_bytes_alloc(EMPTY_KLV_BYTES).unwrap();
        assert_eq!(
            empty.leave_range(),
            (equity::Equity::new(0), equity::Equity::new(0))
        );
        let leaves = Box::new([-2500, 700, 12345, -9]);
        let klv = Klv::<kwg::Node22> {
            kwg: empty.kwg,
            counts: empty.counts,
            range: super::range_of(&*leaves),
            leaves,
            racks: None,
        };
        assert_eq!(
            klv.leave_range(),
            (equity::Equity::new(-2500), equity::Equity::new(12345))
        );
    }

    // however few it gives at a time
    #[test]
    fn tally_leaves_from_gives_what_for_each_tally_leave_does() {
        for leaves in [
            &[][..],
            &[
                (&[1][..], 3.5),
                (&[1, 2], -1.25),
                (&[2], 0.5),
                (&[2, 2, 3], 7.0),
            ],
        ] {
            let klv = kbwg_from_bytes_alloc(make_klv2(leaves)).unwrap();
            let mut whole = Vec::new();
            klv.for_each_tally_leave(4, |tally, value| whole.push((tally.to_vec(), value)));
            assert_eq!(whole.len(), leaves.len());
            for more in [1, 2, 1000] {
                let (mut walk, mut stepped) = (TallyLeaves::begin(4), Vec::new());
                while !klv.tally_leaves_from(&mut walk, more, |tally, value| {
                    stepped.push((tally.to_vec(), value));
                }) {}
                assert_eq!(stepped, whole);
            }
        }
    }

    #[test]
    fn revalued_leaves_are_what_the_function_makes_of_each() {
        let klv = kbwg_from_bytes_alloc(make_klv2(&[
            (&[1], 3.5),
            (&[1, 2], -1.25),
            (&[2], 0.5),
            (&[2, 2, 3], 7.0),
        ]))
        .unwrap();
        let mut before = Vec::new();
        klv.for_each_tally_leave(4, |tally, value| before.push((tally.to_vec(), value)));
        assert_eq!(before.len(), 4);
        let same = klv.revalued(4, |_, value| value);
        let mut kept = Vec::new();
        same.for_each_tally_leave(4, |tally, value| kept.push((tally.to_vec(), value)));
        assert_eq!(kept, before);
        let made = klv.revalued(4, |tally, value| value + 1000 * tally[2] as i32);
        for (tally, value) in &before {
            assert_eq!(
                made.leave_value_from_tally(tally).raw(),
                value + 1000 * tally[2] as i32
            );
        }
        assert_eq!(made.leave_value_from_tally(&[0, 0, 0, 0]).raw(), 0);
    }
}
