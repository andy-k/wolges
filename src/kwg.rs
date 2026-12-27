// Copyright (C) 2020-2026 Andy Kurnia.

use super::{endgame, error, infer::Pause, infer::paused_after, klv};

pub trait Node: Copy + Send + Sync {
    fn new(v: u32) -> Self;
    fn tile(&self) -> u8;
    fn accepts(&self) -> bool;
    fn is_end(&self) -> bool;
    fn arc_index(&self) -> i32;
    // the word a node with these fields is in this layout, or None where one
    // of them does not fit it
    fn pack(tile: u8, accepts: bool, is_end: bool, arc_index: i32) -> Option<u32>;
    // the empty klv of this layout kept in empties, made there at its first
    // use; None where none could be made
    fn kept_empty_klv(empties: &mut klv::EmptyKlvs) -> Option<&klv::Klv<Self>>;
}

#[derive(Clone, Copy)]
pub struct Node22(u32);

impl Node for Node22 {
    #[inline(always)]
    fn new(v: u32) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn tile(&self) -> u8 {
        (self.0 >> 24) as u8
    }

    #[inline(always)]
    fn accepts(&self) -> bool {
        self.0 & 0x800000 != 0
    }

    #[inline(always)]
    fn is_end(&self) -> bool {
        self.0 & 0x400000 != 0
    }

    #[inline(always)]
    fn arc_index(&self) -> i32 {
        (self.0 & 0x3fffff) as i32
    }

    #[inline(always)]
    fn pack(tile: u8, accepts: bool, is_end: bool, arc_index: i32) -> Option<u32> {
        (0..=0x3fffff).contains(&arc_index).then_some(
            u32::from(tile) << 24
                | u32::from(accepts) << 23
                | u32::from(is_end) << 22
                | arc_index as u32,
        )
    }

    #[inline(always)]
    fn kept_empty_klv(empties: &mut klv::EmptyKlvs) -> Option<&klv::Klv<Self>> {
        empties.node22()
    }
}

#[derive(Clone, Copy)]
pub struct Node24(u32);

impl Node for Node24 {
    #[inline(always)]
    fn new(v: u32) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn tile(&self) -> u8 {
        (self.0 & 0x3f) as u8
    }

    #[inline(always)]
    fn accepts(&self) -> bool {
        self.0 & 0x80 != 0
    }

    #[inline(always)]
    fn is_end(&self) -> bool {
        self.0 & 0x40 != 0
    }

    #[inline(always)]
    fn arc_index(&self) -> i32 {
        (self.0 >> 8) as i32
    }

    #[inline(always)]
    fn pack(tile: u8, accepts: bool, is_end: bool, arc_index: i32) -> Option<u32> {
        (tile < 0x40 && (0..=0xffffff).contains(&arc_index)).then_some(
            (arc_index as u32) << 8
                | u32::from(accepts) << 7
                | u32::from(is_end) << 6
                | u32::from(tile),
        )
    }

    #[inline(always)]
    fn kept_empty_klv(empties: &mut klv::EmptyKlvs) -> Option<&klv::Klv<Self>> {
        empties.node24()
    }
}

// a node of one layout in the other, the same tile, flags, and arc; refused
// where the new layout cannot hold it
#[inline(always)]
fn repack_node<Old: Node, New: Node>(node: u32) -> error::Returns<u32> {
    let old = Old::new(node);
    Ok(
        New::pack(old.tile(), old.accepts(), old.is_end(), old.arc_index()).ok_or_else(|| {
            format!(
                "a node of tile {} and arc {} does not fit the new layout",
                old.tile(),
                old.arc_index()
            )
        })?,
    )
}

// a graph's nodes rewritten in place from one layout to the other, the same
// tile, flags, and arc in each; a node the new layout cannot hold stops it
// with the nodes before it rewritten. A part node at the end is left as it is,
// for from_bytes_alloc to refuse.
#[inline(always)]
pub fn repack_in_place<Old: Node, New: Node>(buf: &mut [u8]) -> error::Returns<()> {
    for node in buf.as_chunks_mut::<4>().0 {
        *node = repack_node::<Old, New>(u32::from_le_bytes(*node))?.to_le_bytes();
    }
    Ok(())
}

// a word graph's file read into kbwg's layout, the one layout the engine works
// in: a kwg's nodes are repacked as it loads, a kbwg's are taken as they are
#[inline]
pub fn kbwg_from_bytes_alloc(buf: Vec<u8>, is_kbwg: bool) -> error::Returns<Kwg<Node24>> {
    let read = |at: usize, piece: &mut [u8]| piece.copy_from_slice(&buf[at..at + piece.len()]);
    if is_kbwg {
        Kwg::from_reader::<Node24>(buf.len(), read)
    } else {
        Kwg::from_reader::<Node22>(buf.len(), read)
    }
}

#[inline(always)]
pub fn read_le_u16(bytes: &[u8], p: usize) -> u16 {
    u16::from(bytes[p]) | (u16::from(bytes[p + 1]) << 8)
}

#[inline(always)]
pub fn read_le_u32(bytes: &[u8], p: usize) -> u32 {
    u32::from(bytes[p])
        | (u32::from(bytes[p + 1]) << 8)
        | (u32::from(bytes[p + 2]) << 16)
        | (u32::from(bytes[p + 3]) << 24)
}

pub struct Kwg<N: Node>(pub Vec<N>);

pub struct LetterBits {
    pub letter_bits: Box<[u64]>,
    pub accepting_bits: Box<[u64]>,
}

// a graph's run letters (Kwg::run_letter_bits), found once where the graph
// loads (Kwg::run_letters) for every solver of it to share: none for a graph
// whose runs do not ascend (Kwg::runs_ascend). They borrow their graph, so it
// cannot change while they live, and name it by the address of its nodes
#[derive(Clone)]
pub struct RunLetters<'g> {
    bits: RunBits,
    graph: std::marker::PhantomData<&'g ()>,
}

impl RunLetters<'_> {
    // the run letters held apart from their graph, for a holder of a share of
    // it (endgame::EndgameSolver)
    #[inline(always)]
    pub(crate) fn run_bits(&self) -> &RunBits {
        &self.bits
    }

    // the run letters, if they are of this graph's nodes
    #[inline(always)]
    pub fn of<N: Node>(&self, kwg: &Kwg<N>) -> error::Returns<Option<&SharedBits>> {
        if self.bits.nodes != kwg.0.as_ptr().addr() {
            return Err("the run letters are of another graph".into());
        }
        Ok(self.bits.bits.as_ref())
    }
}

// a word a node, shared: a list, as room for a shared slice cannot be asked
// for but only taken
#[derive(Clone, Debug, PartialEq)]
pub struct SharedBits(std::sync::Arc<Vec<u64>>);

impl std::ops::Deref for SharedBits {
    type Target = [u64];

    #[inline(always)]
    fn deref(&self) -> &[u64] {
        &self.0
    }
}

// run letters held apart from their graph, by what is built of it and lives as
// long (anagrams::RackLengths, RunGraph): lent as RunLetters only to a borrow
// of their own graph (RunBits::of)
#[derive(Clone)]
pub struct RunBits {
    bits: Option<SharedBits>,
    nodes: usize,
}

impl RunBits {
    // the bytes run letters of a graph of this many nodes hold: a word a node,
    // and the shared count's two words with the list's three
    #[inline(always)]
    pub fn bytes_for(nodes: usize) -> usize {
        nodes * std::mem::size_of::<u64>() + 5 * std::mem::size_of::<usize>()
    }

    // the graph's run letters where none are kept
    #[inline]
    pub(crate) fn none_of<N: Node>(kwg: &Kwg<N>) -> Self {
        Self {
            bits: None,
            nodes: kwg.0.as_ptr().addr(),
        }
    }

    // the run letters themselves, for their holder
    #[inline(always)]
    pub fn bits(&self) -> Option<&[u64]> {
        self.bits.as_deref()
    }

    // the run letters lent to a borrow of their graph, refused for another
    #[inline(always)]
    pub fn of<'g, N: Node>(&self, kwg: &'g Kwg<N>) -> error::Returns<RunLetters<'g>> {
        if self.nodes != kwg.0.as_ptr().addr() {
            return Err("the run letters are of another graph".into());
        }
        Ok(RunLetters {
            bits: self.clone(),
            graph: std::marker::PhantomData,
        })
    }
}

// a graph held with its run letters, found once as it is made: read only
// through this, so the letters it lends are always its own
pub struct RunGraph<N: Node> {
    kwg: std::sync::Arc<Kwg<N>>,
    bits: RunBits,
}

impl<N: Node> RunGraph<N> {
    #[inline]
    pub fn new(kwg: Kwg<N>) -> Self {
        Self::new_if(kwg, |_| true)
    }

    // as new, its run letters found only if keep allows the bytes they would
    // hold (as a graph pruned under a memory limit may not), else it has none
    #[inline]
    pub fn new_if(kwg: Kwg<N>, keep: impl FnOnce(usize) -> bool) -> Self {
        let bits = kwg.run_bits_if(keep);
        Self {
            kwg: std::sync::Arc::new(kwg),
            bits,
        }
    }

    // as new, for a graph whose runs ascend by how it was built
    // (build::GameGraph), its run letters found with no scan
    #[inline]
    pub(crate) fn ascending(kwg: Kwg<N>) -> Self {
        let bits = kwg.run_bits_ascending();
        Self {
            kwg: std::sync::Arc::new(kwg),
            bits,
        }
    }

    // a graph of no nodes, to be read only once refill_ascending has filled it
    #[inline]
    pub(crate) fn empty() -> Self {
        let kwg = Kwg::<N>(Vec::new());
        let bits = RunBits {
            bits: None,
            nodes: kwg.0.as_ptr().addr(),
        };
        Self {
            kwg: std::sync::Arc::new(kwg),
            bits,
        }
    }

    // the graph made again in place from buf (Kwg::refill_from_bytes), a graph
    // whose runs ascend by how it was built, and its run letters found again
    // for it with no scan
    #[inline]
    pub(crate) fn refill_ascending(&mut self, buf: &[u8]) -> error::Returns<()> {
        let kwg = std::sync::Arc::get_mut(&mut self.kwg).ok_or("the graph is lent out")?;
        let refilled = kwg.refill_from_bytes(buf);
        self.bits = kwg.run_bits_ascending();
        refilled
    }

    #[inline(always)]
    pub fn kwg(&self) -> &std::sync::Arc<Kwg<N>> {
        &self.kwg
    }

    #[inline(always)]
    pub fn run_letters(&self) -> RunLetters<'_> {
        RunLetters {
            bits: self.bits.clone(),
            graph: std::marker::PhantomData,
        }
    }
}

// kwg::Node22
pub static EMPTY_KWG_BYTES: &[u8] = b"\x00\x00\x40\x00\x00\x00\x40\x00";

pub static EMPTY_KBWG_BYTES: &[u8] = b"\x40\x00\x00\x00\x40\x00\x00\x00";

// how far read_on is: the bytes read, their nodes, and the largest arc
pub(crate) struct Reading<N: Node> {
    pub(crate) at: usize,
    elts: Vec<N>,
    max_arc_index: i32,
    pub(crate) max_tile: Option<u8>,
}

impl<N: Node> Reading<N> {
    pub(crate) fn begin() -> Self {
        Self {
            at: 0,
            elts: Vec::new(),
            max_arc_index: 0,
            max_tile: None,
        }
    }
}

// how far count_on is: the nodes counted from the last one down, the node it
// is at and those begun that wait for it, and how many counts are as they are
// told
#[derive(Default)]
pub(crate) struct Counting {
    done: usize,
    on: Option<i32>,
    waiting: Vec<i32>,
    told: usize,
}

// the bytes a table is read by at a time
pub(crate) const PIECE: usize = if cfg!(test) { 64 } else { 1 << 14 };

// as Vec::with_capacity, but none where there is no room: asked of the
// allocator itself, as after a try_reserve each push is slower
#[inline(always)]
pub(crate) fn with_room<T>(len: usize) -> Option<Vec<T>> {
    let layout = std::alloc::Layout::array::<T>(len).ok()?;
    if layout.size() == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the layout is not of no bytes
    let at = std::ptr::NonNull::new(unsafe { std::alloc::alloc(layout) })?.cast::<T>();
    // SAFETY: the global allocator gave this room with the layout of a Vec of
    // this capacity, none of it is read yet, and nothing else holds it
    Some(unsafe { Vec::from_raw_parts(at.as_ptr(), 0, len) })
}

// as vec![0; len], whose bytes the allocator may have zeroed already, but none
// where it has no room for them
#[inline(always)]
pub(crate) fn zeros(len: usize) -> Option<Vec<u8>> {
    let layout = std::alloc::Layout::array::<u8>(len).ok()?;
    if len == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the layout is not of no bytes
    let at = std::ptr::NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })?;
    // SAFETY: the global allocator gave these len bytes, each a 0, with the
    // layout of a Vec of len bytes, and nothing else holds them
    Some(unsafe { Vec::from_raw_parts(at.as_ptr(), len, len) })
}

fn not_whole_nodes(len: usize) -> error::BoxAnyError {
    format!(
        "a word graph of {len} {} is not whole nodes",
        crate::text::plural(&len, "byte", "bytes")
    )
    .into()
}

impl<N: Node> Kwg<N> {
    #[inline(always)]
    pub fn node(&self, index: i32) -> error::Returns<&N> {
        self.0
            .get(usize::try_from(index)?)
            .ok_or_else(|| format!("node {index} is outside the word graph").into())
    }

    #[inline(always)]
    pub(crate) fn node_in_run(&self, index: i32) -> N {
        self.0[index.cast_unsigned() as usize]
    }

    #[inline(always)]
    pub fn from_bytes_alloc(buf: &[u8]) -> error::Returns<Self> {
        Self::from_reader::<N>(buf.len(), |at, piece| {
            piece.copy_from_slice(&buf[at..at + piece.len()])
        })
    }

    // a graph read from a file of len bytes whose nodes are in Old's layout,
    // whole, each node put in this layout: read(at, piece) fills piece with
    // the file's bytes from at on
    #[inline]
    pub fn from_reader<Old: Node>(
        len: usize,
        mut read: impl FnMut(usize, &mut [u8]),
    ) -> error::Returns<Self> {
        Self::from_pieces::<Old>(0, len, len, &mut read)
    }

    // the same from the len bytes at base on, in pieces of piece_len, a whole
    // number of nodes. every arc must land inside the graph and the last node
    // must end its run, so no walk leaves it. an empty lexicon's dawg is one
    // node; its copy stands in for the empty gaddag a classic game enters at
    // node 1.
    #[inline(never)]
    pub(crate) fn from_pieces<Old: Node>(
        base: usize,
        len: usize,
        piece_len: usize,
        read: &mut impl FnMut(usize, &mut [u8]),
    ) -> error::Returns<Self> {
        let kwg_len = len / 4;
        if kwg_len == 0 || !len.is_multiple_of(4) {
            return Err(not_whole_nodes(len));
        }
        let mut elts = with_room(kwg_len.max(2)).ok_or(endgame::Refused)?;
        let mut buf = zeros(piece_len.min(len)).ok_or(endgame::Refused)?;
        let mut at = 0;
        while at < len {
            let piece = &mut buf[..piece_len.min(len - at)];
            read(base + at, piece);
            for node in piece.as_chunks::<4>().0 {
                elts.push(N::new(repack_node::<Old, N>(u32::from_le_bytes(*node))?));
            }
            at += piece.len();
        }
        Self::finish_nodes(&mut elts)?;
        Ok(Kwg(elts))
    }

    // check_nodes, the largest arc not yet known
    #[inline(always)]
    fn finish_nodes(elts: &mut Vec<N>) -> error::Returns<()> {
        // the largest arc, found in one pass with no early exit
        let max_arc_index = elts.iter().fold(0, |m, node| m.max(node.arc_index()));
        Self::check_nodes(elts, max_arc_index)
    }

    // the checks from_pieces makes of a graph's nodes once they are read, and
    // the copy an empty lexicon's dawg node gets
    #[inline(always)]
    fn check_nodes(elts: &mut Vec<N>, max_arc_index: i32) -> error::Returns<()> {
        let kwg_len = elts.len();
        if max_arc_index as usize >= kwg_len {
            return Err(format!(
                "the word graph points to node {max_arc_index}, past its {kwg_len} {}",
                crate::text::plural(&kwg_len, "node", "nodes")
            )
            .into());
        }
        if !elts[kwg_len - 1].is_end() {
            return Err("the word graph's last node does not end its run".into());
        }
        if kwg_len == 1 {
            elts.push(elts[0]);
        }
        Ok(())
    }

    // from_pieces of a file's len bytes from base on, going on from where
    // reading is till told to pause: the graph, once it is all read
    pub(crate) fn read_on<Old: Node>(
        (base, len): (usize, usize),
        reading: &mut Reading<N>,
        read: &mut impl FnMut(usize, &mut [u8]),
        pause: Option<Pause<'_>>,
    ) -> error::Returns<Option<Self>> {
        let kwg_len = len / 4;
        if kwg_len == 0 || !len.is_multiple_of(4) {
            return Err(not_whole_nodes(len));
        }
        if reading.at == 0 {
            (reading.elts.try_reserve_exact(kwg_len.max(2))).map_err(|_| endgame::Refused)?;
        }
        let mut buf = [0u8; PIECE];
        let mut elts = std::mem::take(&mut reading.elts); // put back at a pause
        while reading.at < len {
            let piece = &mut buf[..PIECE.min(len - reading.at)];
            read(base + reading.at, piece);
            crate::apart(|| {
                let (from, nodes) = (elts.len(), piece.as_chunks::<4>().0);
                elts.resize(from + nodes.len(), N::new(0));
                let mut most = (reading.max_arc_index, 0);
                for (elt, node) in elts[from..].iter_mut().zip(nodes) {
                    *elt = N::new(repack_node::<Old, N>(u32::from_le_bytes(*node))?);
                    most = (most.0.max(elt.arc_index()), most.1.max(elt.tile()));
                }
                reading.max_arc_index = most.0;
                reading.max_tile = reading.max_tile.max(Some(most.1));
                Ok::<_, error::BoxAnyError>(())
            })?;
            reading.at += piece.len();
            if pause.is_some_and(|pause| pause()) {
                reading.elts = elts;
                return Ok(None);
            }
        }
        Self::check_nodes(&mut elts, reading.max_arc_index)?;
        Ok(Some(Kwg(elts)))
    }

    // the graph made again in place from buf, in this layout, as
    // from_bytes_alloc makes one: its nodes go where the graph's were, which
    // allocates only when there are more of them than ever before. On an error
    // it is the empty lexicon's graph instead
    #[inline]
    pub fn refill_from_bytes(&mut self, buf: &[u8]) -> error::Returns<()> {
        let refilled = Self::refill_nodes::<N>(&mut self.0, buf);
        if refilled.is_err() {
            Self::refill_nodes::<Node22>(&mut self.0, EMPTY_KWG_BYTES)?;
        }
        refilled
    }

    // elts made again from buf, a graph's bytes in Old's layout
    #[inline(always)]
    fn refill_nodes<Old: Node>(elts: &mut Vec<N>, buf: &[u8]) -> error::Returns<()> {
        elts.clear();
        let len = buf.len();
        if len == 0 || !len.is_multiple_of(4) {
            return Err(not_whole_nodes(len));
        }
        // as from_pieces, room for an empty lexicon's copied node
        elts.reserve((len / 4).max(2));
        for node in buf.as_chunks::<4>().0 {
            elts.push(N::new(repack_node::<Old, N>(u32::from_le_bytes(*node))?));
        }
        Self::finish_nodes(elts)
    }

    #[inline(always)]
    pub fn seek(&self, mut p: i32, tile: u8) -> i32 {
        if p >= 0 {
            p = self.node_in_run(p).arc_index();
            if p > 0 {
                loop {
                    let node = self.node_in_run(p);
                    if node.tile() == tile {
                        return p;
                    }
                    if node.is_end() {
                        return -1;
                    }
                    p += 1;
                }
            }
        }
        -1 // intentionally return 0 as -1
    }

    #[inline(always)]
    pub fn prefetch(&self, p: i32) {
        if p > 0 {
            let ptr = self.0.as_ptr().wrapping_add(p as usize);
            #[cfg(target_arch = "x86_64")]
            // safety: a prefetch only hints; it reads nothing the program sees
            // and never faults, whatever the address (wrapping_add makes no
            // reference).
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    ptr as *const i8,
                );
            }
            #[cfg(target_arch = "aarch64")]
            // safety: prfm only hints and never faults, whatever the address;
            // the asm writes no register or memory and keeps the flags, as its
            // options say.
            unsafe {
                std::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(nostack, preserves_flags, readonly),
                );
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let _ = ptr;
        }
    }

    // each node's words, into word_counts, all 0 at first; an arc past its end
    // counts none. The nodes begun whose own arcs are still being counted wait
    // in a list, not on the call stack, which a long enough word would outgrow
    fn count_words(&self, word_counts: &mut [u32]) -> error::Returns<()> {
        self.count_on(word_counts, &mut Counting::default(), None)?;
        Ok(())
    }

    // count_words, going on from where counting is till told to pause: whether
    // every node is counted
    pub(crate) fn count_on(
        &self,
        word_counts: &mut [u32],
        counting: &mut Counting,
        pause: Option<Pause<'_>>,
    ) -> error::Returns<bool> {
        const UNCOUNTED: u32 = 0;
        const BEGUN: u32 = !0;
        const NONE: u32 = !0 - 1; // counted, and no words
        let Counting {
            done,
            on,
            waiting,
            told,
        } = counting;
        let mut steps = 0;
        while *done < word_counts.len() {
            let from = word_counts.len() - 1 - *done;
            let mut p = match on.take() {
                Some(p) => p,
                None if word_counts[from] != UNCOUNTED => {
                    *done += 1;
                    continue;
                }
                None => i32::try_from(from)?,
            };
            loop {
                steps += 1;
                if paused_after(steps, pause) {
                    *on = Some(p);
                    return Ok(false);
                }
                let node = self.node_in_run(p);
                word_counts[p as usize] = BEGUN;
                let mut count = u64::from(node.accepts());
                let mut uncounted = None;
                let after = if node.is_end() { 0 } else { p + 1 };
                for next in [node.arc_index(), after] {
                    if next == 0 {
                        continue;
                    }
                    match word_counts.get(next as usize) {
                        Some(&UNCOUNTED) => {
                            uncounted = Some(next);
                            break;
                        }
                        Some(&BEGUN) => {
                            return Err(format!("the word graph loops back to node {next}").into());
                        }
                        Some(&NONE) | None => {}
                        Some(&words) => count += u64::from(words),
                    }
                }
                if let Some(next) = uncounted {
                    waiting.push(p);
                    p = next;
                    continue;
                }
                if count >= u64::from(NONE) {
                    return Err("the word graph holds too many words to count".into());
                }
                word_counts[p as usize] = if count == 0 { NONE } else { count as u32 };
                match waiting.pop() {
                    Some(before) => p = before,
                    None => break,
                }
            }
            *done += 1;
        }
        while let Some(count) = word_counts.get_mut(*told) {
            *count = if *count == NONE { 0 } else { *count };
            *told += 1;
            if paused_after(*told, pause) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline(always)]
    pub fn count_words_alloc(&self) -> error::Returns<Box<[u32]>> {
        let mut word_counts = Vec::new();
        word_counts.try_reserve_exact(self.0.len())?;
        word_counts.resize(self.0.len(), 0);
        self.count_words(&mut word_counts)?;
        Ok(word_counts.into_boxed_slice())
    }

    #[inline(always)]
    pub fn fits_alphabet(&self, alphabet_len: u8) -> bool {
        self.0.iter().all(|node| node.tile() < alphabet_len)
    }

    // whether the graph holds a gaddag beside its dawg, read from its nodes,
    // never a file name: a gaddawg's node 1 is the gaddag's entry, of tile 0,
    // as node 0 is the dawg's, where a graph of only a dawg begins its dawg's
    // first arcs there, and no word holds tile 0
    #[inline(always)]
    pub fn has_gaddag(&self) -> bool {
        self.0.get(1).is_some_and(|node| node.tile() == 0)
    }

    // whether the dawg's words each hold their tiles in order, as a dawg of
    // alphagrams does: every arc's tile is at most the smallest tile of the
    // arcs it leads to (their smallest of all, as a reordered graph does not
    // keep a run's arcs in tile order). Each run of arcs the dawg reaches is
    // read once, and a word out of order ends the walk. A list whose words all
    // happen to be in order passes, being its own list of alphagrams. A graph
    // whose arcs lead outside it does not
    #[inline]
    pub fn dawg_holds_alphagrams(&self) -> bool {
        self.dawg_tiles_ascend().unwrap_or(false)
    }

    fn dawg_tiles_ascend(&self) -> Option<bool> {
        let root = usize::try_from(self.0.first()?.arc_index()).ok()?;
        if root == 0 {
            return Some(true);
        }
        // by run, its smallest tile, 0 until found (no arc is of tile 0)
        let mut smallest = vec![0u8; self.0.len()];
        let mut seen = vec![false; self.0.len()];
        let smallest_of = |smallest: &mut [u8], run: usize| -> Option<u8> {
            if *smallest.get(run)? == 0 {
                let mut tile = u8::MAX;
                for node in self.0.get(run..)? {
                    tile = tile.min(node.tile());
                    if node.is_end() {
                        break;
                    }
                }
                smallest[run] = tile;
            }
            Some(smallest[run])
        };
        let mut stack = vec![root];
        *seen.get_mut(root)? = true;
        while let Some(run) = stack.pop() {
            for node in self.0.get(run..)? {
                let next = usize::try_from(node.arc_index()).ok()?;
                if next != 0 {
                    if smallest_of(&mut smallest, next)? < node.tile() {
                        return Some(false);
                    }
                    if !std::mem::replace(seen.get_mut(next)?, true) {
                        stack.push(next);
                    }
                }
                if node.is_end() {
                    break;
                }
            }
        }
        Some(true)
    }

    // whether every run's tiles ascend, each above the one before, as the
    // graphs built here do: then a tile's node in a run is found by counting
    // the run's tiles below it. A node of no tile, flag, or arc after a run's
    // end is a gap the layout left between runs, part of none
    #[inline(always)]
    pub fn runs_ascend(&self) -> bool {
        self.0.windows(2).all(|pair| {
            let gap = pair[0].tile() == 0
                && !pair[0].accepts()
                && !pair[0].is_end()
                && pair[0].arc_index() == 0;
            pair[0].is_end() || gap || pair[0].tile() < pair[1].tile()
        })
    }

    // by node, the tiles from it to the end of its run: compute_letter_bits's
    // letter_bits, without the accepting bits
    #[inline(always)]
    pub fn run_letter_bits(&self) -> Box<[u64]> {
        let mut letter_bits = vec![0u64; self.0.len()].into_boxed_slice();
        self.fill_run_letter_bits(&mut letter_bits);
        letter_bits
    }

    // run_letter_bits, written into a slice of the graph's length
    #[inline(always)]
    fn fill_run_letter_bits(&self, letter_bits: &mut [u64]) {
        let mut all_acc = 0u64;
        for i in (0..self.0.len()).rev() {
            let node = self.0[i];
            if node.is_end() {
                all_acc = 0;
            }
            all_acc |= 1u64 << node.tile();
            letter_bits[i] = all_acc;
        }
    }

    // the graph's run letters, for a graph whose runs ascend, found once where
    // it loads for every solver of it (RunLetters)
    #[inline]
    pub fn run_letters(&self) -> RunLetters<'_> {
        RunLetters {
            bits: self.run_bits_if(|_| true),
            graph: std::marker::PhantomData,
        }
    }

    // as run_letters, only if keep allows the bytes they would hold (asked
    // only of a graph whose runs ascend), else none, as where there is no room
    // for them: a walk without them finds the same
    #[inline]
    pub fn run_bits_if(&self, keep: impl FnOnce(usize) -> bool) -> RunBits {
        RunBits {
            bits: (self.runs_ascend() && keep(RunBits::bytes_for(self.0.len())))
                .then(|| self.run_bits_made())
                .flatten(),
            nodes: self.0.as_ptr().addr(),
        }
    }

    // the run letters of a graph whose runs ascend by how it was built
    // (build::GameGraph), found with no runs_ascend scan to check that they do
    #[inline]
    pub(crate) fn run_bits_ascending(&self) -> RunBits {
        RunBits {
            bits: self.run_bits_made(),
            nodes: self.0.as_ptr().addr(),
        }
    }

    // the run letters, made in place in the list they are shared in, so no
    // copy is held beside it; none where there is no room for them
    #[inline]
    fn run_bits_made(&self) -> Option<SharedBits> {
        let mut bits = Vec::new();
        bits.try_reserve_exact(self.0.len()).ok()?;
        bits.resize(self.0.len(), 0);
        self.fill_run_letter_bits(&mut bits);
        Some(SharedBits(std::sync::Arc::new(bits)))
    }

    // by node, the tiles from it to the end of its run, and those among them
    // whose arcs end a word, into arcs and accepting, their memory kept
    #[inline(always)]
    pub fn fill_run_bits(&self, arcs: &mut Vec<u64>, accepting: &mut Vec<u64>) {
        let len = self.0.len();
        arcs.clear();
        arcs.resize(len, 0);
        accepting.clear();
        accepting.resize(len, 0);
        let mut all_acc = 0u64;
        let mut accept_acc = 0u64;
        for i in (0..len).rev() {
            let node = self.0[i];
            if node.is_end() {
                all_acc = 0;
                accept_acc = 0;
            }
            let tile_bit = 1u64 << node.tile();
            all_acc |= tile_bit;
            accept_acc |= tile_bit & (-i64::from(node.accepts())) as u64;
            arcs[i] = all_acc;
            accepting[i] = accept_acc;
        }
    }

    #[inline(always)]
    pub fn compute_letter_bits(&self) -> LetterBits {
        let len = self.0.len();
        let mut letter_bits = vec![0u64; len];
        let mut accepting_bits = vec![0u64; len];
        let mut all_acc = 0u64;
        let mut accept_acc = 0u64;
        for i in (0..len).rev() {
            let node = self.0[i];

            if node.is_end() {
                all_acc = 0;
                accept_acc = 0;
            }
            let tile_bit = 1u64 << node.tile();
            all_acc |= tile_bit;
            accept_acc |= tile_bit & (-i64::from(node.accepts())) as u64;
            letter_bits[i] = all_acc;
            accepting_bits[i] = accept_acc;
        }
        LetterBits {
            letter_bits: letter_bits.into_boxed_slice(),
            accepting_bits: accepting_bits.into_boxed_slice(),
        }
    }

    #[inline(always)]
    pub fn count_dawg_words_alloc(&self) -> error::Returns<Box<[u32]>> {
        let mut word_counts = Vec::new();
        self.count_dawg_words_into(&mut Vec::new(), &mut word_counts)?;
        Ok(word_counts.into_boxed_slice())
    }

    // the same, into word_counts, the walk's marks in marks, both their memory
    // kept
    #[inline(always)]
    pub fn count_dawg_words_into(
        &self,
        marks: &mut Vec<u8>,
        word_counts: &mut Vec<u32>,
    ) -> error::Returns<()> {
        // the runs still to walk wait in runs
        fn max_from<N: Node>(nodes: &Kwg<N>, vis: &mut [u8], runs: &mut Vec<u32>) -> i32 {
            let mut ret = 0;
            runs.push(0);
            while let Some(run) = runs.pop() {
                let mut p = run as i32;
                loop {
                    let p_byte_index = (p as usize) / 8;
                    let p_bit = 1 << (p as usize % 8);
                    if vis[p_byte_index] & p_bit != 0 {
                        break;
                    }
                    vis[p_byte_index] |= p_bit;
                    let arc = nodes.node_in_run(p).arc_index();
                    if arc != 0 && vis[(arc as usize) / 8] & (1 << (arc as usize % 8)) == 0 {
                        runs.push(arc as u32);
                    }
                    if nodes.node_in_run(p).is_end() {
                        break;
                    }
                    p += 1;
                }
                ret = ret.max(p);
            }
            ret
        }
        marks.clear();
        marks.reserve_exact(self.0.len().div_ceil(8));
        marks.resize(self.0.len().div_ceil(8), 0);
        word_counts.clear();
        let required_size = max_from(self, marks, word_counts) as usize + 1;
        word_counts.reserve_exact(required_size);
        word_counts.resize(required_size, 0);
        self.count_words(word_counts)
    }

    #[inline(always)]
    pub fn get_word_by_index<F: FnMut(u8)>(
        &self,
        word_counts: &[u32],
        mut p: i32,
        mut idx: u32,
        mut out: F,
    ) -> error::Returns<()> {
        loop {
            let at = usize::try_from(p)?;
            let node = self.0.get(at).ok_or("word graph node out of range")?;
            if idx == 0 && node.accepts() {
                out(node.tile());
                return Ok(());
            }
            let words_at = *word_counts
                .get(at)
                .ok_or("word counts do not cover the node")?;
            let words_here = if node.is_end() {
                words_at
            } else {
                words_at
                    .checked_sub(
                        *word_counts
                            .get(at + 1)
                            .ok_or("word counts do not cover the run")?,
                    )
                    .ok_or("word counts do not match the run")?
            };
            if idx < words_here {
                idx -= u32::from(node.accepts());
                out(node.tile());
                p = node.arc_index();
            } else {
                idx -= words_here;
                if node.is_end() {
                    return Err("the word graph has fewer words than the index".into());
                }
                p = p.checked_add(1).ok_or("word graph node out of range")?;
            }
        }
    }

    #[inline(always)]
    pub fn get_word_index(&self, word_counts: &[u32], p: i32, word: &[u8]) -> error::Returns<u32> {
        self.get_word_index_of(word_counts, p, &mut word.iter().copied())
    }

    #[inline(always)]
    pub fn get_word_index_of<I: Iterator<Item = u8>>(
        &self,
        word_counts: &[u32],
        p: i32,
        iter: &mut I,
    ) -> error::Returns<u32> {
        let mut p = usize::try_from(p)?;
        let mut rank = 0u32;
        let Some(mut tile) = iter.next() else {
            return Ok(!0);
        };
        while p != 0 {
            let first_count = *word_counts.get(p).ok_or("word counts omit a graph node")?;
            let mut node = *self.0.get(p).ok_or("node is outside the word graph")?;
            while node.tile() != tile {
                if node.is_end() {
                    return Ok(!0);
                }
                p += 1;
                node = *self.0.get(p).ok_or("unterminated word graph run")?;
            }
            let count = *word_counts.get(p).ok_or("word counts omit a graph node")?;
            let skipped = first_count
                .checked_sub(count)
                .ok_or("inconsistent word counts")?;
            rank = rank
                .checked_add(skipped)
                .ok_or("word rank is out of range")?;
            match iter.next() {
                Some(next) => {
                    tile = next;
                    rank = rank
                        .checked_add(u32::from(node.accepts()))
                        .ok_or("word rank is out of range")?;
                    p = usize::try_from(node.arc_index())?;
                }
                None => return Ok(if node.accepts() { rank } else { !0 }),
            }
        }
        Ok(!0)
    }

    // slower than just using the index
    #[inline(always)]
    pub(crate) fn get_word_index_of_counted<I: Iterator<Item = u8>>(
        &self,
        word_counts: &[u32],
        mut p: i32,
        iter: &mut I,
    ) -> u32 {
        let mut idx = 0;
        if let Some(mut tile) = iter.next() {
            while p != 0 {
                let mut node = self.node_in_run(p);
                idx += word_counts[p as usize];
                while node.tile() != tile {
                    if node.is_end() {
                        return !0;
                    }
                    p += 1;
                    node = self.node_in_run(p);
                }
                idx -= word_counts[p as usize];
                match iter.next() {
                    Some(t) => {
                        tile = t;
                    }
                    None => {
                        return idx | ((i32::from(node.accepts()) - 1) as u32);
                    }
                }
                idx += u32::from(node.accepts());
                p = node.arc_index();
            }
        }
        !0
    }

    #[inline(always)]
    fn completes_alpha_cross_set(
        &self,
        mut p: i32,
        letters_tally: &[u8],
        next_letter: u8,
        letters_tally_len: u8,
    ) -> bool {
        for letter in next_letter..letters_tally_len {
            for _ in 0..letters_tally[letter as usize] {
                p = self.seek(p, letter);
                if p <= 0 {
                    return false;
                }
            }
        }
        self.node_in_run(p).accepts()
    }

    #[inline(always)]
    pub fn accepts_alpha(&self, letters_tally: &[u8]) -> error::Returns<bool> {
        let letters_tally_len = u8::try_from(letters_tally.len())?;
        Ok(self.accepts_alpha_of_len(letters_tally, letters_tally_len))
    }

    #[inline(always)]
    pub(crate) fn accepts_alpha_of_len(&self, letters_tally: &[u8], letters_tally_len: u8) -> bool {
        self.completes_alpha_cross_set(0, letters_tally, 1, letters_tally_len)
    }

    #[inline(always)]
    pub fn compute_alpha_cross_set(&self, letters_tally: &[u8]) -> error::Returns<u64> {
        let letters_tally_len = u8::try_from(letters_tally.len())?;
        Ok(self.compute_alpha_cross_set_of_len(letters_tally, letters_tally_len))
    }

    #[inline(always)]
    pub(crate) fn compute_alpha_cross_set_of_len(
        &self,
        letters_tally: &[u8],
        letters_tally_len: u8,
    ) -> u64 {
        let mut answer = 1; // always set bit 0 here
        let mut p = self.node_in_run(0).arc_index();
        if p <= 0 {
            return answer;
        }
        for letter in 1..letters_tally_len {
            // 0 should be unused
            for _ in 0..letters_tally[letter as usize] {
                loop {
                    let node = self.node_in_run(p);
                    let tile = node.tile();
                    match tile.cmp(&letter) {
                        std::cmp::Ordering::Greater => {
                            return answer;
                        }
                        std::cmp::Ordering::Less => {
                            if self.completes_alpha_cross_set(
                                p,
                                letters_tally,
                                letter,
                                letters_tally_len,
                            ) {
                                answer |= 1 << tile;
                            }
                            if node.is_end() {
                                return answer;
                            }
                            p += 1;
                        }
                        std::cmp::Ordering::Equal => {
                            let next_p = node.arc_index();
                            if next_p <= 0 {
                                return answer;
                            }
                            p = next_p;
                            break;
                        }
                    }
                }
            }
        }
        loop {
            let node = self.node_in_run(p);
            if self.completes_alpha_cross_set(
                p,
                letters_tally,
                letters_tally_len,
                letters_tally_len,
            ) {
                answer |= 1 << node.tile();
            }
            if node.is_end() {
                break;
            }
            p += 1;
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{alphabet, bites, build, game_config};

    #[inline]
    fn bytes_of(gc: &game_config::GameConfig, words: &[&str]) -> Vec<u8> {
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut buf = Vec::new();
        let mut out = Vec::<bites::Bites>::with_capacity(words.len());
        for w in words {
            reader.set_word(w, &mut buf).unwrap();
            out.push(buf[..].into());
        }
        out.sort_unstable();
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &out,
        )
        .unwrap()
        .to_vec()
    }

    #[inline]
    fn graph_of(gc: &game_config::GameConfig, words: &[&str]) -> Kwg<Node22> {
        Kwg::<Node22>::from_bytes_alloc(&bytes_of(gc, words)).unwrap()
    }

    #[test]
    #[inline]
    fn a_graph_loads_only_whole_nodes_that_stay_inside_it() {
        let bytes = bytes_of(&game_config::make_english_game_config(), &["SEAT", "TEA"]);
        assert!(Kwg::<Node22>::from_bytes_alloc(&bytes).is_ok());
        assert!(Kwg::<Node22>::from_bytes_alloc(&[]).is_err());
        assert!(Kwg::<Node22>::from_bytes_alloc(&bytes[..3]).is_err());
        assert!(Kwg::<Node22>::from_bytes_alloc(&bytes[..bytes.len() - 1]).is_err());

        let num_nodes = (bytes.len() / 4) as u32;
        let with_root_arc = |arc: u32| {
            let mut v = bytes.clone();
            v[..4].copy_from_slice(&((read_le_u32(&bytes, 0) & !0x3fffff) | arc).to_le_bytes());
            v
        };
        assert!(Kwg::<Node22>::from_bytes_alloc(&with_root_arc(num_nodes - 1)).is_ok());
        assert!(Kwg::<Node22>::from_bytes_alloc(&with_root_arc(num_nodes)).is_err());
        assert!(Kwg::<Node22>::from_bytes_alloc(&with_root_arc(0x3fffff)).is_err());

        let mut open = bytes.clone();
        let last = bytes.len() - 4;
        open[last..].copy_from_slice(&(read_le_u32(&bytes, last) & !0x400000).to_le_bytes());
        assert!(Kwg::<Node22>::from_bytes_alloc(&open).is_err());
    }

    #[test]
    #[inline]
    fn a_refilled_graph_is_the_graph_its_bytes_load_to() {
        let fields = |kwg: &Kwg<Node22>| {
            (kwg.0.iter())
                .map(|node| (node.tile(), node.accepts(), node.is_end(), node.arc_index()))
                .collect::<Vec<_>>()
        };
        let gc = game_config::make_english_game_config();
        let big = bytes_of(&gc, &["EAST", "EATS", "SEAT", "SETA", "TEAS"]);
        let small = bytes_of(&gc, &["SEAT", "TEA"]);
        let mut kwg = Kwg::<Node22>::from_bytes_alloc(&big).unwrap();
        let nodes = kwg.0.as_ptr();
        for bytes in [&small[..], &big, EMPTY_KWG_BYTES, &small] {
            kwg.refill_from_bytes(bytes).unwrap();
            assert!(fields(&kwg) == fields(&Kwg::from_bytes_alloc(bytes).unwrap()));
            // as many nodes as before at most, in the same place
            assert_eq!(kwg.0.as_ptr(), nodes);
        }
        // refused as from_bytes_alloc refuses them, leaving the empty graph
        for bytes in [&[][..], &small[..3], &small[..small.len() - 1]] {
            assert!(kwg.refill_from_bytes(bytes).is_err());
            assert!(fields(&kwg) == fields(&Kwg::from_bytes_alloc(EMPTY_KWG_BYTES).unwrap()));
        }
    }

    #[test]
    #[inline]
    fn a_walk_off_the_words_or_round_a_loop_is_an_error() {
        let bytes = bytes_of(&game_config::make_english_game_config(), &["SEAT", "TEA"]);
        let kwg = Kwg::<Node22>::from_bytes_alloc(&bytes).unwrap();
        let counts = kwg.count_words_alloc().unwrap();
        let dawg_root = kwg.node_in_run(0).arc_index();
        let mut word = Vec::new();
        kwg.get_word_by_index(&counts, dawg_root, 1, |t| word.push(t))
            .unwrap();
        assert_eq!(word, [20, 5, 1]); // TEA
        assert!(
            kwg.get_word_by_index(&counts, dawg_root, 2, |_| {})
                .is_err()
        );

        // the S that starts the dawg's first run now leads back to that run
        let mut looping = bytes.clone();
        let at = dawg_root as usize * 4;
        looping[at..at + 4].copy_from_slice(
            &((read_le_u32(&bytes, at) & !0x3fffff) | dawg_root as u32).to_le_bytes(),
        );
        let kwg = Kwg::<Node22>::from_bytes_alloc(&looping).unwrap();
        assert!(kwg.count_words_alloc().is_err());
        assert!(kwg.count_dawg_words_alloc().is_err());
    }

    #[test]
    #[inline]
    fn a_graph_repacks_into_either_layout_and_back() {
        let bytes = bytes_of(&game_config::make_polish_game_config(), &["ZOLZA", "ZABA"]);
        let mut repacked = bytes.clone();
        repack_in_place::<Node22, Node24>(&mut repacked).unwrap();
        let wide = Kwg::<Node24>::from_bytes_alloc(&repacked).unwrap();
        let narrow = Kwg::<Node22>::from_bytes_alloc(&bytes).unwrap();
        assert_eq!(wide.0.len(), narrow.0.len());
        for (w, n) in wide.0.iter().zip(&narrow.0) {
            assert_eq!(
                (w.tile(), w.accepts(), w.is_end(), w.arc_index()),
                (n.tile(), n.accepts(), n.is_end(), n.arc_index())
            );
        }
        repack_in_place::<Node24, Node22>(&mut repacked).unwrap();
        assert_eq!(repacked, bytes);

        // a tile past Node24's six bits, an arc past Node22's 22
        assert!(repack_in_place::<Node22, Node24>(&mut (0x40u32 << 24).to_le_bytes()).is_err());
        assert!(repack_in_place::<Node24, Node22>(&mut (0x400000u32 << 8).to_le_bytes()).is_err());
    }

    #[test]
    #[inline]
    fn a_graph_read_a_piece_at_a_time_is_the_graph_read_whole() {
        let bytes = bytes_of(&game_config::make_polish_game_config(), &["ZOLZA", "ZABA"]);
        let mut repacked = bytes.clone();
        repack_in_place::<Node22, Node24>(&mut repacked).unwrap();
        let whole = Kwg::<Node24>::from_bytes_alloc(&repacked).unwrap();
        for piece_len in [4, 8, 12, bytes.len()] {
            let mut reads = Vec::new();
            let pieces = Kwg::<Node24>::from_pieces::<Node22>(
                0,
                bytes.len(),
                piece_len,
                &mut |at, piece: &mut [u8]| {
                    reads.push((at, piece.len()));
                    piece.copy_from_slice(&bytes[at..at + piece.len()]);
                },
            )
            .unwrap();
            assert_eq!(pieces.0.len(), whole.0.len());
            for (p, w) in pieces.0.iter().zip(&whole.0) {
                assert_eq!(
                    (p.tile(), p.accepts(), p.is_end(), p.arc_index()),
                    (w.tile(), w.accepts(), w.is_end(), w.arc_index())
                );
            }
            // each byte read once, in order, in pieces of at most piece_len
            let mut next = 0;
            for &(at, len) in &reads {
                assert_eq!(at, next);
                assert!(len <= piece_len);
                next += len;
            }
            assert_eq!(next, bytes.len());
        }

        // a whole read's checks: part of a node, or an arc out of the graph
        let mut read = |at: usize, piece: &mut [u8]| {
            piece.copy_from_slice(&bytes[at..at + piece.len()]);
        };
        assert!(Kwg::<Node24>::from_pieces::<Node22>(0, bytes.len() - 2, 4, &mut read).is_err());
        let mut out = bytes.clone();
        out[..4].copy_from_slice(
            &((read_le_u32(&bytes, 0) & !0x3fffff) | (bytes.len() / 4) as u32).to_le_bytes(),
        );
        let mut read = |at: usize, piece: &mut [u8]| {
            piece.copy_from_slice(&out[at..at + piece.len()]);
        };
        assert!(Kwg::<Node24>::from_pieces::<Node22>(0, out.len(), 8, &mut read).is_err());
    }

    #[test]
    #[inline]
    fn a_one_node_graph_is_an_empty_dawg_and_an_empty_gaddag() {
        let kwg = Kwg::<Node22>::from_bytes_alloc(b"\x00\x00\x40\x00").unwrap();
        assert_eq!(kwg.0.len(), 2);
        assert_eq!(kwg.seek(0, 1), -1);
        assert_eq!(kwg.seek(1, 1), -1);
    }

    // a built graph's runs ascend, and so does the one-node empty graph; with
    // the first two nodes of one run swapped (each keeping its arc), they do
    // not
    #[test]
    #[inline]
    fn a_built_graph_runs_ascend_and_a_swapped_run_does_not() {
        let gc = game_config::make_english_game_config();
        let kwg = graph_of(&gc, &["SEAT", "TEA", "EATS", "ETAS"]);
        assert!(kwg.runs_ascend());
        let empty = Kwg::<Node22>::from_bytes_alloc(b"\x00\x00\x40\x00").unwrap();
        assert!(empty.runs_ascend());
        let at = (0..kwg.0.len() - 1).find(|&i| !kwg.0[i].is_end()).unwrap();
        let (a, b) = (kwg.0[at], kwg.0[at + 1]);
        let mut nodes = kwg.0.to_vec();
        nodes[at] =
            Node22::new(Node22::pack(b.tile(), b.accepts(), a.is_end(), b.arc_index()).unwrap());
        nodes[at + 1] =
            Node22::new(Node22::pack(a.tile(), a.accepts(), b.is_end(), a.arc_index()).unwrap());
        assert!(!Kwg(nodes).runs_ascend());
    }

    // gaps between runs, nodes of no tile, flag, or arc that no arc enters, as
    // the layout leaves where a run does not fit, leave a graph's runs
    // ascending and its words the same; past them a swapped run still does not
    // ascend
    #[test]
    #[inline]
    fn gaps_between_runs_leave_them_ascending() {
        let gc = game_config::make_english_game_config();
        let words = ["SEAT", "TEA", "EATS", "ETAS"];
        let kwg = graph_of(&gc, &words);
        let end = (2..kwg.0.len()).find(|&i| kwg.0[i].is_end()).unwrap();
        // two gaps after that run's end, every arc past them moved on
        let mut nodes = (kwg.0.iter())
            .map(|node| {
                let arc = node.arc_index();
                let arc = if arc as usize > end { arc + 2 } else { arc };
                Node22::new(Node22::pack(node.tile(), node.accepts(), node.is_end(), arc).unwrap())
            })
            .collect::<Vec<_>>();
        nodes.splice(end + 1..end + 1, [Node22::new(0), Node22::new(0)]);
        let gapped = Kwg(nodes.clone());
        assert!(gapped.runs_ascend());
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut buf = Vec::new();
        let accepts = |graph: &Kwg<Node22>, word: &[u8]| {
            let p =
                (word.iter()).try_fold(0, |p, &tile| Some(graph.seek(p, tile)).filter(|&p| p > 0));
            p.is_some_and(|p| graph.node_in_run(p).accepts())
        };
        for word in words.iter().chain(&["SEA", "EAST", "TEAS"]) {
            reader.set_word(word, &mut buf).unwrap();
            assert_eq!(accepts(&gapped, &buf), accepts(&kwg, &buf), "{word}");
        }
        let at = (end + 3..nodes.len() - 1)
            .find(|&i| !nodes[i].is_end())
            .unwrap();
        let (a, b) = (nodes[at], nodes[at + 1]);
        nodes[at] =
            Node22::new(Node22::pack(b.tile(), b.accepts(), a.is_end(), b.arc_index()).unwrap());
        nodes[at + 1] =
            Node22::new(Node22::pack(a.tile(), a.accepts(), b.is_end(), a.arc_index()).unwrap());
        assert!(!Kwg(nodes).runs_ascend());
    }

    #[test]
    #[inline]
    fn a_graph_fits_only_an_alphabet_that_has_all_its_tiles() {
        let english = game_config::make_english_game_config();
        let polish = game_config::make_polish_game_config();
        assert!(polish.alphabet().len() > english.alphabet().len());

        let theirs = graph_of(&polish, &["ZOLZA", "ZABA"]);
        assert!(theirs.fits_alphabet(polish.alphabet().len()));
        assert!(!theirs.fits_alphabet(english.alphabet().len()));

        let ours = graph_of(&english, &["SEAT", "TEA"]);
        assert!(ours.fits_alphabet(english.alphabet().len()));
        assert!(ours.fits_alphabet(polish.alphabet().len()));
        assert!(!ours.fits_alphabet(1));
    }

    // the graph of these words as built with this content and order
    #[inline]
    fn built(
        words: &[&str],
        alphagrams: bool,
        content: build::BuildContent,
        order: build::BuildOrder,
    ) -> Kwg<Node24> {
        let gc = game_config::make_english_game_config();
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut buf = Vec::new();
        let mut out = Vec::<bites::Bites>::with_capacity(words.len());
        for w in words {
            reader.set_word(w, &mut buf).unwrap();
            out.push(buf[..].into());
        }
        out.sort_unstable();
        let out = if alphagrams {
            build::make_alphagrams(&out).unwrap()
        } else {
            out.into_boxed_slice()
        };
        kbwg_from_bytes_alloc(
            build::build(content, build::BuildLayout::Wolges, order, &out)
                .unwrap()
                .to_vec(),
            false,
        )
        .unwrap()
    }

    #[test]
    #[inline]
    fn a_graph_says_from_its_nodes_whether_it_holds_a_gaddag_and_alphagrams() {
        use build::{BuildContent::*, BuildOrder::*};
        let words = [
            "BA", "CAB", "ABA", "TEA", "SEAT", "EAST", "EATS", "AB", "ZOO",
        ];
        // in order already, so their own alphagrams
        let ordered = ["AB", "ABC", "ACC", "EST", "AEST", "BOO", "CCC"];
        for (words, alphagrams, content, order, gaddag, holds) in [
            (&words[..], false, Gaddawg, Sorted, true, false),
            (&words[..], false, Gaddawg, Reordered, true, false),
            (&words[..], false, DawgOnly, Sorted, false, false),
            (&words[..], false, DawgOnly, Reordered, false, false),
            (&words[..], true, DawgOnly, Sorted, false, true),
            (&ordered[..], false, Gaddawg, Sorted, true, true),
            (&ordered[..], false, Gaddawg, Reordered, true, true),
            (&ordered[..], false, DawgOnly, Sorted, false, true),
            (&[][..], false, Gaddawg, Sorted, true, true),
        ] {
            let kwg = built(words, alphagrams, content, order);
            assert_eq!(kwg.has_gaddag(), gaddag, "{words:?}");
            assert_eq!(kwg.dawg_holds_alphagrams(), holds, "{words:?}");
        }
        // a word list fails at its first word out of order, wherever its arcs
        // are
        let one_late = built(&["AB", "AC", "ZA"], false, DawgOnly, Reordered);
        assert!(!one_late.dawg_holds_alphagrams());
    }
}
