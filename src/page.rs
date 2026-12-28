// Copyright (C) 2020-2027 Andy Kurnia.

use super::{
    bites, build, endgame, equity, error, fash, game_config,
    game_kind::{GameKind, ScorerOf, Words},
    game_state, infer, inferred, interned, kibitzer, klv, kwg, move_filter, move_picker,
    movegen::{self, Moves as _},
    opponent,
    play_scorer::Scores as _,
    prune, sim, simmer, stats, streams, threats,
};
use rand::TryRng as _;
use std::hash::BuildHasher;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

macro_rules! return_error {
    ($error: expr) => {
        return Err($error.into());
    };
}

// every word graph is kept in kbwg's layout, which holds any graph a kwg does
// as well as the larger ones only a kbwg can. So the move generator, with all
// that is generic over the node, is built once, not once a layout. A kwg is
// read from the caller's bytes a piece at a time, each node put in kbwg's
// layout as it comes (kwg::Kwg::read_on), so a load holds one copy of it, not
// two; a leave table likewise (klv::Klv::read_on).
type Kwg = kwg::Kwg<kwg::Node24>;
type Klv = klv::Klv<kwg::Node24>;

pub fn stitched_z(iterations: f64, alpha: f64) -> Result<f64, String> {
    if !(iterations >= 1.0 && iterations < u64::MAX as f64 && iterations.fract() == 0.0) {
        return Err(format!(
            "iterations: a whole number of at least 1 and below 2^64, found {iterations}"
        ));
    }
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(format!("alpha: above 0 and below 1, found {alpha}"));
    }
    Ok(move_picker::stitched_z(iterations as u64, alpha))
}

fn err_to_str<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

// an error as its message, which Debug would quote; memory it was
// refused, by the allocator or by a cap, is out_of_memory
fn wolges_err(err: error::BoxAnyError) -> String {
    if err.is::<std::collections::TryReserveError>() || err.is::<endgame::Refused>() {
        return OUT_OF_MEMORY.into();
    }
    err.to_string()
}

// what the program that a page runs in tells: the time in milliseconds, the
// same as an endgame reads it, the bytes held, and those of the whole memory,
// which only grows
pub struct Host {
    pub now: fn() -> f64,
    pub clock: endgame::Clock,
    pub held: fn() -> usize,
    pub size: fn() -> usize,
}

// the room the caps' growths under way have reserved, beside the bytes held
static RESERVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Host {
    // a cap in MiB as an endgame, a sim, or a prune keeps to it
    fn cap(&self, max_memory_mb: Option<usize>) -> Option<endgame::MemoryLimit> {
        max_memory_mb.map(|mb| endgame::MemoryLimit {
            bytes: cap_bytes(mb.saturating_mul(1 << 20), (self.size)()),
            held: self.held,
            reserved: Some(&RESERVED),
        })
    }
}

// the draws draw_value_prepare valued, kept for draw_value_of until the next
// prepare (one prepared board an instance), and the rack each rack generated
// is written in; buffers kept, only grown
type DrawValueRoom = (simmer::DrawValueRoom, Vec<u8>);

fn empty_draw_value_room() -> DrawValueRoom {
    (simmer::DrawValueRoom::empty(), Vec::new())
}

// what a page asks of a kind of game past what the shell does
pub trait PageKind: GameKind {
    // where a request names no rules, the names of the usual ones and of those
    // it asks for with zeros_can_end_empty_board
    const RULES: Option<[&'static str; 2]> = None;

    // what an answer says of a play beside what it says for every game: fields
    // written after the play's
    type Beside: serde::Serialize;

    fn beside<N: kwg::Node, L: kwg::Node>(
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        rack: &[u8],
        play: &movegen::Play,
    ) -> Self::Beside;

    // the best plays by equity, one of those that differ in nothing a page
    // shows; false where memory was refused. seen: buffers kept for it
    fn list<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        seen: (&mut interned::Interned, &mut Vec<u8>),
    ) -> error::Returns<bool>;

    // the same, made on from part till told to pause: whether it is done and
    // no memory was refused, none while it is not done; a game may make it
    // whole
    fn list_part<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        seen: (&mut interned::Interned, &mut Vec<u8>),
        _: (&mut movegen::GenPart, infer::Pause<'_>),
    ) -> error::Returns<Option<bool>> {
        Self::list(moves, params, seen).map(Some)
    }

    // what pruning a word graph leaves behind it, let go
    fn let_go_of_prune(_: &mut Self::Moves) {}
}

impl<G: movegen::LaneBits + 'static, const JUMPS: bool, const ANY_SIDE: bool> PageKind
    for Words<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>>
{
    type Beside = NothingBeside;

    #[inline(always)]
    fn beside<N: kwg::Node, L: kwg::Node>(
        _: &movegen::BoardSnapshot<'_, N, L>,
        _: &[u8],
        _: &movegen::Play,
    ) -> NothingBeside {
        NothingBeside {}
    }

    fn list<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        seen: (&mut interned::Interned, &mut Vec<u8>),
    ) -> error::Returns<bool> {
        Ok(list_words(moves, params, seen, None)?.unwrap_or(false))
    }

    fn list_part<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        seen: (&mut interned::Interned, &mut Vec<u8>),
        part: (&mut movegen::GenPart, infer::Pause<'_>),
    ) -> error::Returns<Option<bool>> {
        list_words(moves, params, seen, Some(part))
    }

    fn let_go_of_prune(moves: &mut Self::Moves) {
        moves.let_go_of_prune();
    }
}

// Words's list, whole or in part
fn list_words<
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
    N: kwg::Node,
    L: kwg::Node,
>(
    moves: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    params: &movegen::GenMovesParams<'_, N, L>,
    (seen, key): (&mut interned::Interned, &mut Vec<u8>),
    part: Option<(&mut movegen::GenPart, infer::Pause<'_>)>,
) -> error::Returns<Option<bool>> {
    let mut refused = false;
    if !part.as_ref().is_some_and(|(part, _)| part.begun()) {
        seen.clear();
    }
    let game_config = params.board_snapshot.game_config;
    // a play seen is one of the same equity, placement, score, and tiles
    let mut dedup = |equity: equity::Equity, play: &movegen::Play| match play {
        movegen::Play::Exchange { .. } => true,
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } => {
            key.clear();
            key.extend_from_slice(&equity.raw().to_le_bytes());
            key.extend([*down as u8, *lane as u8, *idx as u8]);
            key.extend_from_slice(&score.raw().to_le_bytes());
            let tiles = key.len();
            key.extend_from_slice(word);
            key[tiles..].sort_unstable();
            match seen.add(key) {
                Some((_, new)) => new,
                None => {
                    refused = true;
                    false
                }
            }
        }
    };
    let mut generate = |moves: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>| {
        moves.gen_moves_filtered_lean_walked::<movegen::OncePerScore, _, _>(
            params,
            movegen::PlacePredicate::AcceptAll,
            klv::AdjustLeave::Identity,
            match game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                    movegen::EquityPredicate::AcceptAll
                }
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                    movegen::EquityPredicate::Dyn(&mut dedup)
                }
            },
        )
    };
    let done = match part {
        Some(part) => moves.gen_in_parts(game_config, part, generate)?,
        None => {
            generate(moves)?;
            true
        }
    };
    Ok((done || refused).then_some(!refused))
}

#[derive(serde::Serialize)]
pub struct NothingBeside {}

// the tiles a play leaves on the rack, and the play as text
#[derive(serde::Serialize)]
pub struct LeaveAndText {
    pub leave: Vec<u8>,
    pub text: String,
}

type PlayJson<'a, K> = kibitzer::JsonPlayRef<'a, ScorerOf<K>>;
type ValuedPlayJson<'a, K> = kibitzer::JsonPlayRefWithEquity<'a, ScorerOf<K>>;

// a valued play with what its game says beside it
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct ShownPlay<'a, K: PageKind> {
    #[serde(flatten)]
    valued: ValuedPlayJson<'a, K>,
    #[serde(flatten)]
    beside: K::Beside,
}

// a board as every call reads it, and the rack to move on it
type Position<'a> = (
    &'a movegen::BoardSnapshot<'a, kwg::Node24, kwg::Node24>,
    &'a [u8],
);

fn shown<'a, K: PageKind>(
    (board_snapshot, rack): Position<'_>,
    (play, equity): (&'a movegen::Play, f64),
) -> ShownPlay<'a, K> {
    ShownPlay {
        valued: ValuedPlayJson::<K> {
            equity,
            play: play.into(),
        },
        beside: K::beside(board_snapshot, rack, play),
    }
}

pub struct Page<K: PageKind> {
    host: Host,
    kwgs: Cache<CachedKwg>,
    loads: std::sync::Mutex<Made<Option<LoadJob>>>,
    klvs: Cache<CachedKlv>,
    rules: std::sync::Arc<Cache<CachedRules<K>>>,
    // the graph each lexicon was last pruned to for a sim. The lexicon loaded
    // again or evicted takes its graph along
    late_kwgs: Cache<HeldLateKwg>,
    // the inference tables of the rules and the leave table infer was last
    // asked about, made by the first infer to need them. One set at a time, as
    // a set holds two numbers for each multiset of up to a rack's tiles: infer
    // asked about other rules or another table makes its own in their place,
    // and the table loaded again or evicted takes them along
    infer_tables: std::sync::Mutex<Option<HeldInfer>>,
    draw_values: std::sync::Mutex<DrawValueRoom>,
    analyze_jobs: std::sync::Mutex<Jobs<AnalyzeJob<K>>>,
    draw_value_jobs: std::sync::Mutex<Jobs<DrawValueJob<K>>>,
    kbwg_jobs: std::sync::Mutex<Jobs<PruneJob<K>>>,
    kbwgs_built: std::sync::Mutex<Made<Vec<u8>>>,
    inferences: std::sync::Mutex<Inferences<K>>,
    infer_pairs: std::sync::Mutex<Jobs<InferPairJob>>,
    infer_leaves: std::sync::Mutex<Jobs<InferLeaveJob>>,
    infer_imports: std::sync::Mutex<Jobs<InferImportJob>>,
    threats: std::sync::Mutex<ThreatsMade<K>>,
    sims: std::sync::Mutex<Sims<K>>,
    endgames: std::sync::Mutex<Endgames<K>>,
    shortlists: std::sync::Mutex<Shortlists<K>>,
}

// the rules a request asks for
fn rules_asked<K: PageKind>(req_str: &str, named: String) -> Result<String, String> {
    #[derive(serde::Deserialize)]
    struct Asked {
        zeros_can_end_empty_board: Option<bool>,
    }
    let Some([usual, zeros]) = K::RULES else {
        return Ok(named);
    };
    let asked = serde_json::from_str::<Asked>(req_str).map_err(err_to_str)?;
    Ok(match asked.zeros_can_end_empty_board {
        Some(true) => zeros.into(),
        _ => usual.into(),
    })
}

fn random_seed() -> Result<u64, String> {
    rand::rngs::SysRng.try_next_u64().map_err(err_to_str)
}

fn cached<T>(
    cache: &Cache<T>,
    key: &str,
    missing: &'static str,
) -> Result<std::sync::Arc<T>, String> {
    let cache = cache.read().map_err(err_to_str)?;
    Ok(cache.get(key).ok_or(missing)?.clone())
}

impl<K: PageKind> Page<K> {
    // each rules by its name; a leave table of no values is loaded as noleave
    pub fn new(
        host: Host,
        rules: impl IntoIterator<Item = (String, game_config::GameConfig)>,
    ) -> Result<Self, String> {
        let mut cached = fash::MyHashMap::default();
        for (name, game_config) in rules {
            // each operation a request runs is checked here, once, so no
            // request checks it again
            for op in [
                game_config::Op::Generation,
                game_config::Op::Inference,
                game_config::Op::Sim,
                game_config::Op::Endgame,
            ] {
                game_config.supports(op).map_err(wolges_err)?;
            }
            cached.insert(name, CachedRules::new(game_config)?.into());
        }
        let mut klvs = fash::MyHashMap::default();
        let none = CachedKlv::new(Klv::empty().map_err(wolges_err)?)?;
        klvs.insert("noleave".into(), none.into());
        let mut kwgs = fash::MyHashMap::default();
        if !K::TAKES_GRAPH {
            let none = Kwg::from_bytes_alloc(kwg::EMPTY_KBWG_BYTES).map_err(wolges_err)?;
            kwgs.insert(String::new(), CachedKwg::new(none).into());
        }
        Ok(Self {
            host,
            kwgs: std::sync::RwLock::new(kwgs),
            loads: Default::default(),
            klvs: std::sync::RwLock::new(klvs),
            rules: std::sync::Arc::new(std::sync::RwLock::new(cached)),
            late_kwgs: Default::default(),
            infer_tables: Default::default(),
            draw_values: std::sync::Mutex::new(empty_draw_value_room()),
            analyze_jobs: Default::default(),
            draw_value_jobs: Default::default(),
            kbwg_jobs: Default::default(),
            kbwgs_built: Default::default(),
            inferences: Default::default(),
            infer_pairs: Default::default(),
            infer_leaves: Default::default(),
            infer_imports: Default::default(),
            threats: Default::default(),
            sims: Default::default(),
            endgames: Default::default(),
            shortlists: Default::default(),
        })
    }

    fn kwg(&self, key: &str) -> Result<std::sync::Arc<CachedKwg>, String> {
        // the graph of none, of a game that takes none
        let key = if K::TAKES_GRAPH { key } else { "" };
        cached(&self.kwgs, key, "missing kwg")
    }

    fn klv(&self, key: &str) -> Result<std::sync::Arc<CachedKlv>, String> {
        cached(&self.klvs, key, "missing klv")
    }

    fn rules(&self, key: &str) -> Result<std::sync::Arc<CachedRules<K>>, String> {
        let key = match K::RULES {
            Some([usual, zeros]) if key != zeros => usual,
            _ => key,
        };
        cached(&self.rules, key, "missing game_config")
    }

    // a word graph in the layout of a kwg (Node22) or a kbwg (Node24), its
    // bytes read a piece at a time
    pub fn load_kwg<N: kwg::Node>(
        &self,
        key: String,
        len: usize,
        mut read: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), String> {
        let mut reading = kwg::Reading::begin();
        let graph = Kwg::read_on::<N>((0, len), &mut reading, &mut read, None)
            .map_err(wolges_err)?
            .ok_or("precache: not done")?;
        self.hold_kwg(key, CachedKwg::of(graph, reading.max_tile))
    }

    // a leave table, its graph in either layout, in place of any before it,
    // and the inference tables made from that one forgotten
    pub fn load_klv<N: kwg::Node>(
        &self,
        key: String,
        len: usize,
        mut read: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), String> {
        let mut reading = klv::Reading::begin();
        let table = Klv::read_on::<N>(len, &mut reading, &mut read, None)
            .map_err(wolges_err)?
            .ok_or("precache: not done")?;
        self.hold_klv(key, CachedKlv::of(table, reading.graph.max_tile)?)
    }

    // precache_new: a table read in steps, of a file of len bytes, under key,
    // in place of any before it once it is all read. kind: kwg, kbwg, klv, or
    // kblv2
    pub fn precache_new(&self, kind: &str, key: String, len: u32) -> Result<u32, String> {
        let table = match kind {
            "kwg" | "kbwg" => Table::Graph(kwg::Reading::begin()),
            "klv" | "kblv2" => Table::Leaves(klv::Reading::begin()),
            _ => {
                return Err(format!(
                    "precache: {} is not \"kwg\", \"kbwg\", \"klv\", or \"kblv2\"",
                    error::Quoted(&kind)
                ));
            }
        };
        let job = LoadJob {
            key,
            len: len as usize,
            wide: kind.starts_with("kb"),
            table,
        };
        (self.loads.lock().map_err(err_to_str)?).hold(Some(job))
    }

    // a load taken on, its file given again (its length, and read as load_kwg
    // takes it): done, the answer is null
    pub fn precache_step(
        &self,
        handle: u32,
        (len, mut read): (usize, impl FnMut(usize, &mut [u8])),
        req_str: &str,
    ) -> Result<String, String> {
        let req = serde_json::from_str::<StepRequest>(req_str).map_err(err_to_str)?;
        let late = self.late(req.ms)?;
        let pause = late.as_ref().map(|late| late as infer::Pause<'_>);
        let mut loads = self.loads.lock().map_err(err_to_str)?;
        let held = (loads.live.get_mut(&handle)).ok_or_else(|| no_load(handle))?;
        let job = held
            .as_mut()
            .ok_or_else(|| format!("precache {handle} is done"))?;
        if len != job.len {
            return Err(format!(
                "precache {handle}: the file is of {} bytes, not {len}",
                job.len
            ));
        }
        let read = &mut read;
        let part = (0, job.len);
        let ended = match &mut job.table {
            Table::Graph(reading) => match job.wide {
                true => Kwg::read_on::<kwg::Node24>(part, reading, read, pause),
                false => Kwg::read_on::<kwg::Node22>(part, reading, read, pause),
            }
            .map(|graph| graph.map(|graph| Loaded::Graph(graph, reading.max_tile))),
            Table::Leaves(reading) => match job.wide {
                true => Klv::read_on::<kwg::Node24>(job.len, reading, read, pause),
                false => Klv::read_on::<kwg::Node22>(job.len, reading, read, pause),
            }
            .map(|table| table.map(|table| Loaded::Leaves(table, reading.graph.max_tile))),
        };
        if let Ok(None) = ended {
            return Ok(format!(r#"{{"done":false,"walked":{:?}}}"#, job.walked()));
        }
        let key = held.take().map(|job| job.key).unwrap_or_default();
        match ended.map_err(wolges_err)? {
            Some(Loaded::Graph(graph, max_tile)) => {
                self.hold_kwg(key, CachedKwg::of(graph, max_tile))?
            }
            Some(Loaded::Leaves(table, max_tile)) => {
                self.hold_klv(key, CachedKlv::of(table, max_tile)?)?
            }
            None => {}
        }
        Ok(r#"{"done":true,"walked":1.0,"answer":null}"#.into())
    }

    pub fn precache_free(&self, handle: u32) -> Result<(), String> {
        (self.loads.lock().map_err(err_to_str)?.live.remove(&handle))
            .map(|_| ())
            .ok_or_else(|| no_load(handle))
    }

    fn hold_kwg(&self, key: String, graph: CachedKwg) -> Result<(), String> {
        self.forget_late_kwg(&key)?;
        let mut kwgs = self.kwgs.write().map_err(err_to_str)?;
        kwgs.insert(key, graph.into());
        Ok(())
    }

    fn hold_klv(&self, key: String, table: CachedKlv) -> Result<(), String> {
        self.forget_infer_tables(&key)?;
        let mut klvs = self.klvs.write().map_err(err_to_str)?;
        klvs.insert(key, table.into());
        Ok(())
    }

    // Forget a cached word graph. Callers that load lexicons on demand need a
    // way to give the memory back; without one, a long-lived instance keeps
    // every lexicon it has ever been asked for. Returns whether the key was
    // there.
    //
    // A call already in flight is unaffected: each call clones the Arc
    // before doing any work, so this drops the name; the memory goes back to
    // the allocator when the last user (a live sim among them) is done with
    // it. A later call naming an evicted key gets the usual "missing kwg",
    // which is the point -- the failure is loud.
    pub fn evict_kwg(&self, key: &str) -> Result<bool, String> {
        self.forget_late_kwg(key)?;
        let mut kwgs = self.kwgs.write().map_err(err_to_str)?;
        Ok(kwgs.remove(key).is_some())
    }

    // Same, for a leave-value table. See evict_kwg.
    pub fn evict_klv(&self, key: &str) -> Result<bool, String> {
        self.forget_infer_tables(key)?;
        let mut klvs = self.klvs.write().map_err(err_to_str)?;
        Ok(klvs.remove(key).is_some())
    }

    fn forget_late_kwg(&self, lexicon: &str) -> Result<(), String> {
        self.late_kwgs.write().map_err(err_to_str)?.remove(lexicon);
        Ok(())
    }

    fn forget_infer_tables(&self, leave: &str) -> Result<(), String> {
        let mut cached = self.infer_tables.lock().map_err(err_to_str)?;
        if cached.as_ref().is_some_and(|held| held.leave == leave) {
            *cached = None;
        }
        Ok(())
    }
}

// tile numbering follows alphabet order (not necessarily unicode order).
// rack: array of numbers. 0 for blank, 1 for A.
// board: 2D array of numbers. 0 for empty, 1 for A, -1 for blank-as-A.
// count: maximum number of moves returned.
// (note: equal moves are not stably sorted;
//  different counts may tie-break the last move differently.)
// lexicon: kwg.
// leave: klv.
// rules: hardcoded on startup.
// exchanges: how many exchanges the rack's player has made, so rules with a
//  cap offer none past it.
#[derive(serde::Deserialize)]
struct AnalyzeRequest {
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    #[serde(rename = "count")]
    max_gen: usize,
    lexicon: String,
    leave: String,
    rules: String,
    exchanges: i16,
    pass_as_candidate: bool, // PassPolicy::AsACandidate, else OnlyWhenForced
}

#[derive(serde::Deserialize)]
struct ScoreRequest {
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    leave: String,
    rules: String,
    plays: Vec<kibitzer::JsonPlay>,
}

// a cached word graph with its largest tile, found once as it loads, so that
// checking it against a request's rules is one comparison instead of a read of
// every node (kwg::Kwg::fits_alphabet) on every request.
struct CachedKwg {
    kwg: std::sync::Arc<Kwg>,
    max_tile: Option<u8>,
}

impl CachedKwg {
    fn new(graph: Kwg) -> Self {
        let max_tile = graph.0.iter().map(kwg::Node::tile).max();
        Self::of(graph, max_tile)
    }

    fn of(graph: Kwg, max_tile: Option<u8>) -> Self {
        Self {
            kwg: std::sync::Arc::new(graph),
            max_tile,
        }
    }

    // kwg::Kwg::fits_alphabet's answer, from the tile found at load
    fn fits_alphabet(&self, alphabet_len: u8) -> bool {
        self.max_tile.is_none_or(|tile| tile < alphabet_len)
    }
}

// a table being read in steps, its file given again at each one, so that no
// copy of it is held
struct LoadJob {
    key: String,
    len: usize,
    wide: bool, // whether its nodes are in the kbwg's layout
    table: Table,
}

enum Table {
    Graph(kwg::Reading<kwg::Node24>),
    Leaves(klv::Reading<kwg::Node24>),
}

// a table read, with its largest tile
enum Loaded {
    Graph(Kwg, Option<u8>),
    Leaves(Klv, Option<u8>),
}

impl LoadJob {
    // the share of the file's bytes read
    fn walked(&self) -> f64 {
        let at = match &self.table {
            Table::Graph(reading) => reading.at,
            Table::Leaves(reading) => reading.graph.at + reading.at,
        };
        at as f64 / self.len.max(1) as f64
    }
}

fn no_load(handle: u32) -> String {
    format!("precache {handle}: none such, or freed")
}

// the most a leave may be worth either way, in thousandths of a point: half of
// what an equity holds, the other half left for a play's score, which no rules
// can outgrow (GameConfig::check_leaves). A leave table with a value
// past it is refused as it loads, so no request needs to check its values.
pub const LEAVE_LIMIT: i32 = i32::MAX / 2;

// a cached leave table with its largest tile, found once as it loads, so that
// checking it against a request's rules is one comparison, as for a word
// graph.
struct CachedKlv {
    klv: std::sync::Arc<Klv>,
    max_tile: Option<u8>,
}

impl CachedKlv {
    fn new(table: Klv) -> Result<Self, String> {
        let max_tile = table.max_tile();
        Self::of(table, max_tile)
    }

    fn of(table: Klv, max_tile: Option<u8>) -> Result<Self, String> {
        let (min_leave, max_leave) = table.leave_range();
        let (min_leave, max_leave) = (min_leave.raw(), max_leave.raw());
        if min_leave < -LEAVE_LIMIT || max_leave > LEAVE_LIMIT {
            return_error!(format!(
                "leave: has values from {min_leave} to {max_leave} thousandths of a point, past {LEAVE_LIMIT} either way"
            ));
        }
        Ok(Self {
            max_tile,
            klv: std::sync::Arc::new(table),
        })
    }

    // klv::Klv::fits_alphabet's answer, from the tile found at load
    fn fits_alphabet(&self, alphabet_len: u8) -> bool {
        self.max_tile.is_none_or(|tile| tile < alphabet_len)
    }
}

type Cache<T> = std::sync::RwLock<fash::MyHashMap<String, std::sync::Arc<T>>>;

// a cached game config with its move generators: one is made the first time
// a request needs one while none is free, and lent to it (CachedRules::lend),
// so no request makes its own, and given back when the request is done; the
// table of no leaves, made once, for walks that read none; and the buffers of
// the analyze requests done, for the next ones (AnalyzeRoom, PlayScoreRoom),
// and the buffers answers are written in (try_json_kept)
struct CachedRules<K: PageKind> {
    game_config: std::sync::Arc<game_config::GameConfig>,
    movegens: std::sync::Mutex<Vec<K::Moves>>,
    no_leaves: Klv,
    analyze_rooms: std::sync::Mutex<Vec<AnalyzeRoom>>,
    play_score_rooms: std::sync::Mutex<Vec<PlayScoreRoom<K>>>,
    answers: std::sync::Mutex<Vec<Vec<u8>>>,
    threats_rooms: std::sync::Mutex<Vec<ThreatsRoom<K>>>,
}

impl<K: PageKind> std::ops::Deref for CachedRules<K> {
    type Target = game_config::GameConfig;

    fn deref(&self) -> &game_config::GameConfig {
        &self.game_config
    }
}

impl<K: PageKind> CachedRules<K> {
    fn new(game_config: game_config::GameConfig) -> Result<Self, String> {
        Ok(Self {
            game_config: std::sync::Arc::new(game_config),
            movegens: Default::default(),
            no_leaves: Klv::empty().map_err(wolges_err)?,
            analyze_rooms: Default::default(),
            play_score_rooms: Default::default(),
            answers: Default::default(),
            threats_rooms: Default::default(),
        })
    }

    // a free generator, reset for any word graph (each request may name
    // another), or one made if none is free
    fn lend(&self) -> Result<Lent<'_, K>, String> {
        Ok(Lent {
            rules: self,
            movegen: Some(self.own_generator()?),
        })
    }

    // a generator of its own for what outlives a request (a threats question,
    // a sim, an endgame), the free one if any (so that no second is made while
    // it sits idle), let go with what takes it: one such grows its generator's
    // buffers as far as it walks, and the rules keep none so grown
    fn own_generator(&self) -> Result<K::Moves, String> {
        Ok((self.own_generator_within(None)?).ok_or(OUT_OF_MEMORY)?)
    }

    // own_generator's, one made within memory (none: no limit): none where it
    // has no room
    fn own_generator_within(
        &self,
        memory: Option<endgame::MemoryLimit>,
    ) -> Result<Option<K::Moves>, String> {
        let free = self.movegens.lock().map_err(err_to_str)?.pop();
        match free {
            Some(mut movegen) => {
                movegen.reset_for_another_kwg();
                // a refusal of its last request's is not this one's
                movegen.begin_within(memory);
                Ok(Some(movegen))
            }
            None => Ok(K::Moves::new_within(&self.game_config, memory)),
        }
    }

    // a generator lent and taken (Lent::take) given back, free for the next
    // request; it is kept only when no other is free, as a page's requests
    // come one at a time, so that the rules hold one free generator's memory
    // at most (one they have no room to keep is let go)
    fn give_back(&self, movegen: K::Moves) {
        if let Ok(mut free) = self.movegens.lock()
            && free.is_empty()
            && free.try_reserve(1).is_ok()
        {
            free.push(movegen);
        }
    }
}

// a room let go kept by its rules only when they keep none: a page's requests
// come one at a time, so one room is all the next takes, and the memory kept
// is one room's (a second question's room, alive at once, is let go)
fn keep_room<T>(rooms: &std::sync::Mutex<Vec<T>>, room: T) {
    if let Ok(mut rooms) = rooms.lock()
        && rooms.is_empty()
        && rooms.try_reserve(1).is_ok()
    {
        rooms.push(room);
    }
}

// a room a request takes from where its rules keep them (one made if none is
// there), given back as the request lets it go
struct Taken<'r, T> {
    rooms: &'r std::sync::Mutex<Vec<T>>,
    room: Option<T>,
}

impl<'r, T: Default> Taken<'r, T> {
    fn from(rooms: &'r std::sync::Mutex<Vec<T>>) -> Result<Self, String> {
        let room = rooms.lock().map_err(err_to_str)?.pop().unwrap_or_default();
        Ok(Self {
            rooms,
            room: Some(room),
        })
    }
}

impl<T> std::ops::Deref for Taken<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        let Some(room) = &self.room else {
            unreachable!("a taken room is held till it is let go");
        };
        room
    }
}

impl<T> std::ops::DerefMut for Taken<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        let Some(room) = &mut self.room else {
            unreachable!("a taken room is held till it is let go");
        };
        room
    }
}

// a room the rules have no room to keep is let go
impl<T> Drop for Taken<'_, T> {
    fn drop(&mut self) {
        if let Some(room) = self.room.take() {
            keep_room(self.rooms, room);
        }
    }
}

// what analyze grows, kept by its rules for the next analyze there: the
// position as read, and for a jumbled game the plays seen, each as its
// equity, placement, score, and tiles in tile order, with its scratch
#[derive(Default)]
struct AnalyzeRoom {
    kibitzer: kibitzer::Kibitzer,
    seen: interned::Interned,
    key: Vec<u8>,
}

// what scoring plays grows, kept by its rules for the next request there: the
// game state (made the first time, of these rules), the position as read, and
// the scorer
struct PlayScoreRoom<K: PageKind> {
    game_state: Option<game_state::GameState>,
    kibitzer: kibitzer::Kibitzer,
    ps: ScorerOf<K>,
    words: Vec<u8>,
    word_ends: Vec<usize>,
}

impl<K: PageKind> Default for PlayScoreRoom<K> {
    fn default() -> Self {
        Self {
            game_state: None,
            kibitzer: kibitzer::Kibitzer::new(),
            ps: ScorerOf::<K>::new(),
            words: Vec::new(),
            word_ends: Vec::new(),
        }
    }
}

// a generator lent to a request, given back to the rules (held by reference
// or shared) as the request lets it go
struct Lent<'r, K: PageKind> {
    rules: &'r CachedRules<K>,
    movegen: Option<K::Moves>,
}

impl<K: PageKind> std::ops::Deref for Lent<'_, K> {
    type Target = K::Moves;

    fn deref(&self) -> &K::Moves {
        let Some(movegen) = &self.movegen else {
            unreachable!("a lent generator is held till it is given back");
        };
        movegen
    }
}

impl<K: PageKind> std::ops::DerefMut for Lent<'_, K> {
    fn deref_mut(&mut self) -> &mut K::Moves {
        let Some(movegen) = &mut self.movegen else {
            unreachable!("a lent generator is held till it is given back");
        };
        movegen
    }
}

impl<K: PageKind> Drop for Lent<'_, K> {
    fn drop(&mut self) {
        if let Some(movegen) = self.movegen.take() {
            self.rules.give_back(movegen);
        }
    }
}

// the buffers a threats question lives in, given back to its rules
type ThreatsRoom<K> = threats::ThreatsRoom<<K as GameKind>::Moves>;

impl<K: PageKind> Page<K> {
    pub fn analyze(&self, req_str: &str) -> Result<String, String> {
        self.whole(self.analyze_job(req_str)?)
    }

    // analyze_new: analyze in steps (Job)
    pub fn analyze_new(&self, req_str: &str) -> Result<u32, String> {
        let job = self.analyze_job(req_str)?;
        (self.analyze_jobs.lock().map_err(err_to_str)?).hold(Some(Box::new(job)))
    }

    // its last answer lists count of the plays, all of them kept
    pub fn analyze_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<StepCount>(req_str).map_err(err_to_str)?;
        if let Some(Some(job)) =
            (self.analyze_jobs.lock().map_err(err_to_str)?.live).get_mut(&handle)
        {
            job.most = req.count;
        }
        self.step_on(&self.analyze_jobs, handle, req_str)
    }

    // count of the plays of an analyze that is done, from the one at from on,
    // as analyze lists them, or as many as there are: none past the last
    pub fn analyze_part(&self, handle: u32, from: u32, count: u32) -> Result<String, String> {
        let jobs = self.analyze_jobs.lock().map_err(err_to_str)?;
        let job = match jobs.live.get(&handle) {
            Some(Some(job)) if job.told => job,
            Some(Some(_)) => return Err(format!("analyze {handle} is not done")),
            _ => return Err(no_job::<K, AnalyzeJob<K>>(handle)),
        };
        let plays = part_of(job.move_generator.plays(), from, count);
        try_json_kept(&job.game_config, &ValuedPlaysJson::<K>(plays, PhantomData))?
            .ok_or_else(|| OUT_OF_MEMORY.into())
    }

    pub fn analyze_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.analyze_jobs, handle)
    }

    fn analyze_job(&self, req_str: &str) -> Result<AnalyzeJob<K>, String> {
        let req = serde_json::from_str::<AnalyzeRequest>(req_str).map_err(err_to_str)?;
        let kwg = self.kwg(&req.lexicon)?;
        let klv = self.klv(&req.leave)?;
        let game_config = self.rules(&req.rules)?;

        if req.exchanges < 0 {
            return_error!(format!("exchanges: must be >= 0, found {}", req.exchanges));
        }
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return_error!(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        if !klv.fits_alphabet(game_config.alphabet().len()) {
            return_error!(format!(
                "leave: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }

        let mut room = (game_config.analyze_rooms.lock().map_err(err_to_str)?)
            .pop()
            .unwrap_or_default();
        (room.kibitzer)
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        let move_generator = game_config.own_generator()?;
        Ok(AnalyzeJob {
            kwg,
            klv,
            game_config,
            move_generator,
            req,
            room,
            part: movegen::GenPart::default(),
            written: None,
            most: None,
            told: false,
        })
    }
}

// analyze: its request read, the plays being listed, then, in steps, as much
// of the answer as is written and the plays it holds
struct AnalyzeJob<K: PageKind> {
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    game_config: std::sync::Arc<CachedRules<K>>,
    move_generator: K::Moves,
    req: AnalyzeRequest,
    room: AnalyzeRoom,
    part: movegen::GenPart,
    written: Option<(TryWriter, usize)>,
    most: Option<usize>, // the plays its answer lists, none for all
    told: bool,
}

impl<K: PageKind> Job<K> for AnalyzeJob<K> {
    const NAME: &'static str = "analyze";

    fn go_on(
        &mut self,
        _: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        let moves = &mut self.move_generator;
        if self.written.is_none() {
            let vocab_view = movegen::Vocab::bare(&self.kwg.kwg);
            let params = movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &self.room.kibitzer.board_tiles,
                    &self.game_config,
                    &vocab_view,
                    &self.klv.klv,
                ),
                rack: &self.req.rack,
                max_gen: self.req.max_gen,
                num_exchanges_by_this_player: self.req.exchanges,
                pass_policy: if self.req.pass_as_candidate {
                    movegen::PassPolicy::AsACandidate
                } else {
                    movegen::PassPolicy::OnlyWhenForced
                },
                dynamic_leaves: None,
            };
            let seen = (&mut self.room.seen, &mut self.room.key);
            let listed = match pause {
                None => K::list(moves, &params, seen).map(Some),
                Some(pause) => K::list_part(moves, &params, seen, (&mut self.part, pause)),
            };
            let Some(listed) = listed.map_err(wolges_err)? else {
                return Ok(None);
            };
            if !listed || moves.out_of_memory() {
                return_error!(OUT_OF_MEMORY.to_string());
            }
        }
        let plays = moves.plays();
        let plays = &plays[..self.most.unwrap_or(usize::MAX).min(plays.len())];
        let Some(pause) = pause else {
            let plays = ValuedPlaysJson::<K>(plays, PhantomData);
            let json = try_json_kept(&self.game_config, &plays)?;
            self.told = json.is_some();
            return json.map(Some).ok_or_else(|| OUT_OF_MEMORY.into());
        };
        let (writer, at) = self.written.get_or_insert_with(|| {
            let list = Vec::new();
            let refused = false;
            (TryWriter { list, refused }, 0)
        });
        if *at > plays.len() {
            writer.list.clear();
            *at = 0;
        }
        while let Some(play) = plays.get(*at) {
            writer.list_next(*at);
            let play = ValuedPlayJson::<K>::from(play);
            serde_json::to_writer(Writing(writer), &play).map_err(err_to_str)?;
            *at += 1;
            if !writer.refused && infer::paused_after(*at, Some(pause)) {
                return Ok(None);
            }
        }
        writer.list_end(*at);
        if writer.refused {
            return_error!(OUT_OF_MEMORY.to_string());
        }
        self.told = true;
        String::from_utf8(std::mem::take(&mut writer.list))
            .map(Some)
            .map_err(err_to_str)
    }

    fn is_kept(&self) -> bool {
        self.told
    }

    // the plays listed, sorted, and written, each a third
    fn walked(&self) -> f64 {
        match &self.written {
            None => self.part.walked() * 2.0 / 3.0,
            Some((_, at)) => {
                let plays = self.move_generator.plays().len().max(1);
                (2.0 + *at as f64 / plays as f64) / 3.0
            }
        }
    }

    fn let_go(self, _: &Page<K>) {
        self.game_config.give_back(self.move_generator);
        keep_room(&self.game_config.analyze_rooms, self.room);
    }
}

// valued plays as a list of kibitzer::JsonPlayWithEquity writes them, each
// written from where it is held
struct ValuedPlaysJson<'a, K>(&'a [movegen::ValuedMove], PhantomData<K>);

impl<K: PageKind> serde::Serialize for ValuedPlaysJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(ValuedPlayJson::<K>::from))
    }
}

impl<K: PageKind> Page<K> {
    pub fn play_score(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<ScoreRequest>(req_str).map_err(err_to_str)?;
        let kwg = self.kwg(&req.lexicon)?;
        let klv = self.klv(&req.leave)?;
        let game_config = self.rules(&req.rules)?;

        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return_error!(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        if !klv.fits_alphabet(game_config.alphabet().len()) {
            return_error!(format!(
                "leave: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }

        let mut taken = Taken::<PlayScoreRoom<K>>::from(&game_config.play_score_rooms)?;
        let room = &mut *taken;
        // a kept game state reset is as a new one is made
        let game_state =
            (room.game_state).get_or_insert_with(|| game_state::GameState::new(&game_config));
        game_state.reset();
        let kibitzer = &mut room.kibitzer;
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        game_state
            .board_tiles
            .copy_from_slice(&kibitzer.board_tiles);
        let mut num_unseen_tiles = kibitzer
            .available_tally
            .iter()
            .map(|&x| x as usize)
            .sum::<usize>();
        let mut unseen_tiles = (0u8..)
            .zip(kibitzer.available_tally.iter())
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize));
        for i in 1..game_config.num_players() as usize {
            let len_this_rack = std::cmp::min(num_unseen_tiles, game_config.rack_size() as usize);
            let rack = &mut game_state.players[i].rack;
            rack.clear();
            rack.reserve(len_this_rack);
            for _ in 0..len_this_rack {
                rack.push(unseen_tiles.next().unwrap());
            }
            num_unseen_tiles -= len_this_rack;
        }
        game_state.bag.set_from_iter(unseen_tiles);
        game_state.players[0].rack.clear();
        game_state.players[0].rack.extend(&req.rack);

        let vocab_view = movegen::Vocab::bare(&kwg.kwg);
        let board_snapshot = &movegen::BoardSnapshot::new(
            &kibitzer.board_tiles,
            &game_config,
            &vocab_view,
            &klv.klv,
        );

        let answer = ScoredPlaysJson {
            plays: &req.plays,
            scoring: std::cell::RefCell::new(PlayScoring::<K> {
                ps: &mut room.ps,
                board_snapshot,
                game_state,
                words: &mut room.words,
                word_ends: &mut room.word_ends,
            }),
        };
        try_json_kept(&game_config, &answer)?.ok_or_else(|| OUT_OF_MEMORY.into())
    }
}

// what scoring a play reads, and the invalid words it finds, kept by the room
// as one list of tiles and where each word ends
struct PlayScoring<'a, 'b, K: PageKind> {
    ps: &'a mut ScorerOf<K>,
    board_snapshot: &'a movegen::BoardSnapshot<'b, kwg::Node24, kwg::Node24>,
    game_state: &'a game_state::GameState,
    words: &'a mut Vec<u8>,
    word_ends: &'a mut Vec<usize>,
}

// a scored play as play_score answers it, its words and play read where they
// are held
#[derive(serde::Serialize)]
#[serde(bound = "", tag = "result")]
enum ScoredPlayRef<'a, K: PageKind> {
    #[serde(rename = "error")]
    Error { error: String },
    #[serde(rename = "scored")]
    Scored {
        canonical: bool,
        valid: bool,
        invalid_words: WordsJson<'a, K>,
        #[serde(flatten)]
        play: ShownPlay<'a, K>,
    },
}

// words held as one list of tiles and each word's end, written as a list of
// lists
struct WordsJson<'a, K> {
    kind: PhantomData<K>,
    words: &'a [u8],
    ends: &'a [usize],
}

impl<K: PageKind> serde::Serialize for WordsJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        serializer.collect_seq(
            starts
                .zip(self.ends)
                .map(|(from, &to)| LineJson::<K>(&self.words[from..to], PhantomData)),
        )
    }
}

// a line's tiles, a blank's as the tile it stands for
struct LineJson<'a, K>(&'a [u8], PhantomData<K>);

impl<K: PageKind> serde::Serialize for LineJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let number = |&tile: &u8| ScorerOf::<K>::number_of(tile).unsigned_abs();
        serializer.collect_seq(self.0.iter().map(number))
    }
}

// a request's plays, each scored as it is written, so that no list of results
// is made
struct ScoredPlaysJson<'a, 'b, K: PageKind> {
    plays: &'a [kibitzer::JsonPlay],
    scoring: std::cell::RefCell<PlayScoring<'a, 'b, K>>,
}

impl<K: PageKind> serde::Serialize for ScoredPlaysJson<'_, '_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.plays.len()))?;
        let mut scoring = self.scoring.borrow_mut();
        let PlayScoring {
            ps,
            board_snapshot,
            game_state,
            words,
            word_ends,
        } = &mut *scoring;
        for json_play in self.plays {
            let adjusted = decode_json_play::<K>(json_play).and_then(|play| {
                ps.validate_play(board_snapshot, game_state, &play)
                    .map(|adjusted| (play, adjusted))
                    .map_err(|err| err.to_string())
            });
            let (play, adjusted_play) = match adjusted {
                Err(err) => {
                    seq.serialize_element(&ScoredPlayRef::<K>::Error { error: err })?;
                    continue;
                }
                Ok(plays) => plays,
            };
            let is_canonical = adjusted_play.is_none();
            let mut canonical_play = adjusted_play.unwrap_or(play);
            let recounted_score = ps.compute_score(board_snapshot, &canonical_play);
            if let movegen::Play::Place { ref mut score, .. } = canonical_play {
                *score = equity::Equity::new(recounted_score);
            }
            let recounted_equity = ps
                .compute_equity(
                    board_snapshot,
                    game_state,
                    &canonical_play,
                    move_filter::LEAVE_SCALE_DENOM,
                    recounted_score,
                )
                .map_err(serde::ser::Error::custom)?;
            words.clear();
            word_ends.clear();
            K::each_line(ps, board_snapshot, &canonical_play, |word, valid| {
                if !valid {
                    words.extend_from_slice(word);
                    word_ends.push(words.len());
                }
            });
            seq.serialize_element(&ScoredPlayRef::<K>::Scored {
                canonical: is_canonical,
                valid: word_ends.is_empty(),
                invalid_words: WordsJson::<K> {
                    kind: PhantomData,
                    words,
                    ends: word_ends,
                },
                play: shown::<K>(
                    (board_snapshot, &game_state.current_player().rack),
                    (
                        &canonical_play,
                        recounted_equity as f64 / equity::SCALE as f64,
                    ),
                ),
            })?;
        }
        seq.end()
    }
}

// an analyzer's calls: the letters that fit every empty square beside a tile,
// and sims a caller steps, stops, resumes, and changes between calls. Requests
// and answers are JSON strings, as analyze's are, and every failure is an
// error the call throws, none a trap; each call is a thin export over a part
// that returns its own errors.

// the tables a request names, as the caches hold them
struct Tables<K: PageKind> {
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    game_config: std::sync::Arc<CachedRules<K>>,
}

impl<K: PageKind> Page<K> {
    // each checked against the rules: a word graph or leave table with tiles
    // the rules lack is refused
    fn tables(&self, lexicon: &str, leave: &str, rules: &str) -> Result<Tables<K>, String> {
        let kwg = self.kwg(lexicon)?;
        let klv = self.klv(leave)?;
        let game_config = self.rules(rules)?;
        let alphabet_len = game_config.alphabet().len();
        if !kwg.fits_alphabet(alphabet_len) {
            return Err(format!(
                "lexicon: has tiles the {rules} rules do not have",
                rules = error::Quoted(&rules)
            ));
        }
        if !klv.fits_alphabet(alphabet_len) {
            return Err(format!(
                "leave: has tiles the {rules} rules do not have",
                rules = error::Quoted(&rules)
            ));
        }
        Ok(Tables {
            kwg,
            klv,
            game_config,
        })
    }
}

// draw_value_prepare: the position before a draw (the board, the leave the
// drawer kept, and the tiles the draw came from: the bag, the true one where
// both racks are known) under the lexicon, the leave table, and the rules
#[derive(serde::Deserialize)]
struct DrawValuePrepareRequest {
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    #[serde(default)]
    lexicon: String,
    leave: String,
    #[serde(default)]
    rules: String,
    kept: Vec<u8>,
    unseen: Vec<u8>,
}

// draw_value_of: the tiles drawn
#[derive(serde::Deserialize)]
struct DrawValueOfRequest {
    drawn: Vec<u8>,
}

// draw_value_prepare's answer: the mean and the standard deviation of the
// value over every draw, and their ways as draws
#[derive(serde::Serialize)]
struct DrawValuePrepared {
    mean: f64,
    sd: f64,
    draws: DrawsCount,
}

// draw_value_of's answer: wolges's simmer::DrawValue, its deviation as sd and
// its ways as draws
#[derive(serde::Serialize)]
struct DrawValueAnswer {
    value: f64,
    vs_average: f64,
    below: f64,
    equal: f64,
    mean: f64,
    sd: f64,
    draws: DrawsCount,
}

// a count of ways: exact, a JSON integer, where it fits 128 bits; past that, a
// JSON float (null past a float's range)
#[derive(serde::Serialize)]
#[serde(untagged)]
enum DrawsCount {
    Exact(u128),
    Float(f64),
}

impl From<simmer::Ways> for DrawsCount {
    fn from(ways: simmer::Ways) -> Self {
        match ways {
            simmer::Ways::Exact(ways) => Self::Exact(ways),
            ways => Self::Float(ways.count()),
        }
    }
}

// a draw_value_prepare under way. The room it fills is the page's, which has
// nothing prepared till it is done
struct DrawValueJob<K: PageKind> {
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    game_config: std::sync::Arc<CachedRules<K>>,
    move_generator: K::Moves,
    kibitzer: kibitzer::Kibitzer,
    kept: Vec<u8>,
    unseen: Vec<u8>,
    draws: usize,
    room: DrawValueRoom,
    by: ValuedBy,
}

// how a draw's rack is valued: each generated while they are few (and under
// rules no sheet is made for), else by the census sheet in the inference
// tables of its rules and leave table, kept for the next call as infer keeps
// them
enum ValuedBy {
    Generation(Box<simmer::Drawing>),
    Sheet(Box<ValuedBySheet>),
}

struct ValuedBySheet {
    held: HeldInfer,
    filling: Option<klv::TallyLeaves>,
    listing: infer::Listing,
}

impl<K: PageKind> Job<K> for DrawValueJob<K> {
    const NAME: &'static str = "draw_value";

    fn go_on(
        &mut self,
        _: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        let vocab = movegen::Vocab::bare(&self.kwg.kwg);
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.kibitzer.board_tiles,
            &self.game_config,
            &vocab,
            &self.klv.klv,
        );
        let (value_room, rack) = &mut self.room;
        let draw = (&self.kept[..], &self.unseen[..]);
        let done = match &mut self.by {
            ValuedBy::Generation(drawing) => infer::draw_value_generated_on(
                (value_room, rack),
                &mut self.move_generator,
                board_snapshot,
                draw,
                drawing,
                pause,
            ),
            ValuedBy::Sheet(sheet) => {
                let ValuedBySheet {
                    held,
                    filling,
                    listing,
                } = &mut **sheet;
                if let Some(walk) = filling {
                    if !(held.tables).fill_leaves(&self.klv.klv, walk, pause) {
                        return Ok(None);
                    }
                    *filling = None;
                }
                infer::draw_value_listed_on(
                    &mut held.tables,
                    value_room,
                    &mut self.move_generator,
                    board_snapshot,
                    draw,
                    listing,
                    pause,
                )
            }
        }
        .map_err(wolges_err)?;
        if !done {
            return Ok(None);
        }
        let (mean, sd, ways) = value_room.prepared().ok_or("no draws prepared")?;
        serde_json::to_string(&DrawValuePrepared {
            mean,
            sd,
            draws: ways.into(),
        })
        .map(Some)
        .map_err(err_to_str)
    }

    // the sheet, where one is made, and the draws valued count alike
    fn walked(&self) -> f64 {
        let valued = self.room.0.valued() as f64 / self.draws.max(1) as f64;
        match &self.by {
            ValuedBy::Generation(_) => valued,
            ValuedBy::Sheet(sheet) => (sheet.listing.walked() + valued) / 2.0,
        }
    }

    fn let_go(self, page: &Page<K>) {
        self.game_config.give_back(self.move_generator);
        // not over what another prepared meanwhile
        if let Ok(mut room) = page.draw_values.lock()
            && (self.room.0.prepared().is_some() || room.0.prepared().is_none())
        {
            *room = self.room;
        }
        if let ValuedBy::Sheet(sheet) = self.by {
            page.give_back_infer_tables((sheet.held, sheet.filling), &self.klv);
        }
    }
}

impl<K: PageKind> Page<K> {
    pub fn draw_value_prepare(&self, req_str: &str) -> Result<String, String> {
        self.whole(self.draw_value_job(req_str)?)
    }

    // draw_value_new: draw_value_prepare in steps (Job). What was prepared
    // before is let go
    pub fn draw_value_new(&self, req_str: &str) -> Result<u32, String> {
        let job = self.draw_value_job(req_str)?;
        (self.draw_value_jobs.lock().map_err(err_to_str)?).hold(Some(Box::new(job)))
    }

    pub fn draw_value_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.step_on(&self.draw_value_jobs, handle, req_str)
    }

    pub fn draw_value_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.draw_value_jobs, handle)
    }

    fn draw_value_job(&self, req_str: &str) -> Result<DrawValueJob<K>, String> {
        let req = serde_json::from_str::<DrawValuePrepareRequest>(req_str).map_err(err_to_str)?;
        let Tables {
            kwg,
            klv,
            game_config,
        } = self.tables(&req.lexicon, &req.leave, &req.rules)?;
        // the board read alone: kept and unseen are taken as given
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        let len = usize::from(game_config.alphabet().len());
        let kept = tally_of(len, "kept", &req.kept)?[..len].to_vec();
        let unseen = tally_of(len, "unseen", &req.unseen)?[..len].to_vec();
        let k = infer::draw_size(&game_config, &kept, &unseen).map_err(wolges_err)?;
        let move_generator = game_config.own_generator()?;
        let vocab = movegen::Vocab::bare(&kwg.kwg);
        let mut ways = Vec::new();
        let draws = infer::count_tallies_of_size_in(&unseen, usize::from(k), &mut ways);
        let generate = K::Moves::infers_by_rack()
            || (game_config.supports(game_config::Op::Inference).is_err())
            || infer::draw_value_generates(
                &game_config,
                &vocab,
                &kibitzer.board_tiles,
                (&kept, &unseen, k),
                &mut ways,
            );
        let by = if generate {
            ValuedBy::Generation(Box::new(simmer::Drawing::begin()))
        } else {
            let (held, filling) = self.take_infer_tables((req.rules, req.leave), &game_config)?;
            ValuedBy::Sheet(Box::new(ValuedBySheet {
                held,
                filling,
                listing: infer::Listing::begin(),
            }))
        };
        let mut room = self.draw_values.lock().map_err(err_to_str)?;
        room.0.forget();
        let room = std::mem::replace(&mut *room, empty_draw_value_room());
        Ok(DrawValueJob {
            kwg,
            klv,
            game_config,
            move_generator,
            kibitzer,
            kept,
            unseen,
            draws,
            room,
            by,
        })
    }

    pub fn draw_value_of(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<DrawValueOfRequest>(req_str).map_err(err_to_str)?;
        let room = self.draw_values.lock().map_err(err_to_str)?;
        let value_room = &room.0;
        if value_room.prepared().is_none() {
            return Err("nothing prepared: call draw_value_prepare first".into());
        }
        let len = value_room.letters();
        let drawn = tally_of(len, "drawn", &req.drawn)?;
        let value = value_room.of(&drawn[..len]).map_err(wolges_err)?;
        serde_json::to_string(&DrawValueAnswer {
            value: value.value,
            vs_average: value.vs_average,
            below: value.below,
            equal: value.equal,
            mean: value.mean,
            sd: value.deviation,
            draws: value.ways.into(),
        })
        .map_err(err_to_str)
    }
}

// a tally a tile of len letters, what naming the tiles' field: the file
// formats number at most 64 tiles
fn tally_of(len: usize, what: &str, tiles: &[u8]) -> Result<[u8; 64], String> {
    let mut tally = [0u8; 64];
    for &tile in tiles {
        match tally[..len.min(64)].get_mut(usize::from(tile)) {
            Some(count) if *count < u8::MAX => *count += 1,
            _ => return Err(format!("{what}: {tile} is no tile of the rules")),
        }
    }
    Ok(tally)
}

// hooks: a board, as analyze's, with its lexicon and rules
#[derive(serde::Deserialize)]
struct HooksRequest {
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    rules: String,
}

// an empty square: the letters that make the across run of tiles through it a
// word, and those that make the down run one; null where no tile is beside it
// that way, so no word is made that way
#[derive(serde::Serialize)]
struct HookSquare {
    row: i8,
    col: i8,
    across: Option<Vec<u8>>,
    down: Option<Vec<u8>>,
}

// every empty square with a tile beside it, row by row
#[derive(serde::Serialize)]
struct HooksAnswer {
    squares: Vec<HookSquare>,
}

impl<K: PageKind> Page<K> {
    pub fn hooks(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<HooksRequest>(req_str).map_err(err_to_str)?;
        let kwg = self.kwg(&req.lexicon)?;
        let game_config = self.rules(&req.rules)?;
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        let mut hooks = Vec::new();
        let mut generator = game_config.lend()?;
        K::hooks_into(
            &mut *generator,
            &movegen::BoardSnapshot::new(
                &kibitzer.board_tiles,
                &game_config,
                &movegen::Vocab::bare(&kwg.kwg),
                &game_config.no_leaves,
            ),
            &mut hooks,
        );
        let alphabet_len = game_config.alphabet().len();
        let squares = (hooks.iter())
            .map(|hook| HookSquare {
                row: hook.row,
                col: hook.col,
                across: crate::hooks::letters(hook.across, alphabet_len).map(Iterator::collect),
                down: crate::hooks::letters(hook.down, alphabet_len).map(Iterator::collect),
            })
            .collect::<Vec<_>>();
        serde_json::to_string(&HooksAnswer { squares }).map_err(err_to_str)
    }
}

// the inference tables made for a rules and a leave table (the multiset
// lattice with the table's values on it, and an inference's scratch)
struct HeldInfer {
    rules: String,
    leave: String,
    tables: infer::InferTables,
}

// prune_pays: rules, a board as endgame_new takes one, and how many searches
// the page will run on a graph pruned for it (1 or more)
#[derive(serde::Deserialize)]
struct PrunePaysRequest {
    rules: String,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    uses: u64,
}

impl<K: PageKind> Page<K> {
    pub fn prune_pays(&self, req_str: &str) -> Result<bool, String> {
        let req = serde_json::from_str::<PrunePaysRequest>(req_str).map_err(err_to_str)?;
        let game_config = self.rules(&req.rules)?;
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        Ok(prune::pays(
            &game_config,
            &kibitzer.board_tiles,
            usize::from(game_config.rack_size()),
            req.uses as usize,
        ))
    }
}

// a lexicon's graph pruned for a sim, with the rules and the board it was
// pruned for
struct HeldLateKwg {
    rules: String,
    board_tiles: Box<[u8]>,
    kwg: std::sync::Arc<CachedKwg>,
}

impl<K: PageKind> Page<K> {
    // the lexicon's graph held that was pruned for these rules and this very
    // board, if any; else the one held for the lexicon goes, so that it and
    // the one to be made are never held at once. A board with tiles added is
    // pruned anew too: the tiles may be a phony left standing, beside which a
    // valid move makes a word the graph held dropped
    fn held_late_kwg(
        &self,
        lexicon: &str,
        rules: &str,
        board_tiles: &[u8],
    ) -> Result<Option<std::sync::Arc<CachedKwg>>, String> {
        let mut cached = self.late_kwgs.write().map_err(err_to_str)?;
        if let Some(held) = cached.get(lexicon)
            && held.rules == rules
            && held.board_tiles[..] == board_tiles[..]
        {
            return Ok(Some(held.kwg.clone()));
        }
        cached.remove(lexicon);
        Ok(None)
    }

    // a graph pruned from the lexicon's own, held for these rules and this
    // board
    fn hold_late_kwg(
        &self,
        lexicon: String,
        rules: String,
        board_tiles: &[u8],
        kwg: &std::sync::Arc<CachedKwg>,
    ) -> Result<(), String> {
        let held = HeldLateKwg {
            rules,
            board_tiles: board_tiles.into(),
            kwg: kwg.clone(),
        };
        (self.late_kwgs.write().map_err(err_to_str)?).insert(lexicon, held.into());
        Ok(())
    }
}

// build_kbwg: the board's prune of the lexicon's graph (precached whole), as
// kbwg bytes (precache_kbwg takes them): the words endgame_new and sim_new
// prune to, made into the same graph. With max_memory_mb (MiB) the prune is
// taken within it, as theirs is, and refused (out_of_memory) where it has not
// room. An endgame or sim given the bytes so precached, with pruned: true,
// takes them as its graph and prunes nothing again
#[derive(serde::Deserialize)]
struct BuildKbwgRequest {
    lexicon: String,
    rules: String,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    #[serde(deserialize_with = "nullable")]
    max_memory_mb: Option<usize>,
}

// a lexicon's graph being pruned for a board, with all it reads: without the
// words unknown, each growth taken within memory, if given
struct PruneJob<K: PageKind> {
    game_config: std::sync::Arc<CachedRules<K>>,
    kwg: std::sync::Arc<CachedKwg>,
    board_tiles: Box<[u8]>,
    move_generator: K::Moves,
    memory: Option<endgame::MemoryLimit>,
    unknown: Vec<bites::Bites>,
    words: Vec<bites::Bites>,
    builder: build::Builder,
    part: prune::PrunePart,
}

impl<K: PageKind> PruneJob<K> {
    fn new(
        (game_config, kwg): (std::sync::Arc<CachedRules<K>>, std::sync::Arc<CachedKwg>),
        board_tiles: &[u8],
        memory: Option<endgame::MemoryLimit>,
        unknown: Vec<bites::Bites>,
    ) -> Result<Self, String> {
        Ok(Self {
            move_generator: game_config.own_generator()?,
            game_config,
            kwg,
            board_tiles: board_tiles.into(),
            memory,
            unknown,
            words: Vec::new(),
            builder: build::Builder::default(),
            part: prune::PrunePart::begin(),
        })
    }

    fn prune_on(&mut self, pause: Option<infer::Pause<'_>>) -> Result<prune::Pruned, String> {
        if !self.part.found() {
            let found = prune::words_on(
                &mut self.move_generator,
                &movegen::BoardSnapshot::new(
                    &self.board_tiles,
                    &self.game_config,
                    &movegen::Vocab::bare(&self.kwg.kwg),
                    &self.game_config.no_leaves,
                ),
                self.memory.as_ref(),
                &mut self.words,
                &self.unknown,
                (&mut self.part, pause),
            )
            .map_err(wolges_err)?;
            if !matches!(found, prune::Pruned::Built) {
                return Ok(found);
            }
            // its buffers go before the build makes its own
            K::let_go_of_prune(&mut self.move_generator);
        }
        prune::build_on(
            &self.game_config,
            self.memory.as_ref(),
            (&self.words, &mut self.builder),
            (&mut self.part, pause),
        )
        .map_err(wolges_err)
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        let bytes = self.builder.built();
        let mut out = Vec::new();
        endgame::room_in(self.memory.as_ref(), &mut out, bytes.len()).map_err(|_| OUT_OF_MEMORY)?;
        out.extend_from_slice(bytes);
        Ok(out)
    }

    // the graph built, all else let go; none where the memory has not room
    fn graph(self) -> Result<Option<Kwg>, String> {
        let bytes = self.builder.built();
        let mut graph = kwg::Kwg(Vec::new());
        // as many nodes as the bytes hold, and room for an empty lexicon's two
        let nodes = (bytes.len() / 4).max(2);
        if endgame::room_in(self.memory.as_ref(), &mut graph.0, nodes).is_err() {
            return Ok(None);
        }
        graph.refill_from_bytes(bytes).map_err(wolges_err)?;
        Ok(Some(graph))
    }
}

impl<K: PageKind> Job<K> for PruneJob<K> {
    const NAME: &'static str = "build_kbwg";

    fn go_on(
        &mut self,
        page: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        match self.prune_on(pause)? {
            prune::Pruned::Paused => Ok(None),
            prune::Pruned::Refused => Err(OUT_OF_MEMORY.into()),
            prune::Pruned::Built => {
                let bytes = self.bytes()?;
                let mut built = page.kbwgs_built.lock().map_err(err_to_str)?;
                Ok(Some(built.hold(bytes)?.to_string()))
            }
        }
    }

    fn walked(&self) -> f64 {
        self.part.walked()
    }

    fn let_go(self, _: &Page<K>) {}
}

impl<K: PageKind> Page<K> {
    pub fn build_kbwg(&self, req_str: &str) -> Result<Vec<u8>, String> {
        let mut job = self.prune_job(req_str)?;
        match job.prune_on(None)? {
            prune::Pruned::Built => job.bytes(),
            prune::Pruned::Paused | prune::Pruned::Refused => Err(OUT_OF_MEMORY.into()),
        }
    }

    // build_kbwg in steps, its answer a handle whose bytes build_kbwg_take
    // gives
    pub fn build_kbwg_new(&self, req_str: &str) -> Result<u32, String> {
        let job = self.prune_job(req_str)?;
        (self.kbwg_jobs.lock().map_err(err_to_str)?).hold(Some(Box::new(job)))
    }

    pub fn build_kbwg_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.step_on(&self.kbwg_jobs, handle, req_str)
    }

    pub fn build_kbwg_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.kbwg_jobs, handle)
    }

    // the bytes of a graph built in steps, let go of here
    pub fn build_kbwg_take(&self, built: u32) -> Result<Vec<u8>, String> {
        (self.kbwgs_built.lock().map_err(err_to_str)?.live)
            .remove(&built)
            .ok_or_else(|| format!("built kbwg {built}: none such, or taken"))
    }

    fn prune_job(&self, req_str: &str) -> Result<PruneJob<K>, String> {
        let req = serde_json::from_str::<BuildKbwgRequest>(req_str).map_err(err_to_str)?;
        let kwg = self.kwg(&req.lexicon)?;
        let game_config = self.rules(&req.rules)?;
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        let memory = self.host.cap(req.max_memory_mb);
        PruneJob::new(
            (game_config, kwg),
            &kibitzer.board_tiles,
            memory,
            Vec::new(),
        )
    }
}

// a list written as there is room for it; once a growth is refused, each write
// after it is let go, so that the refusal makes no error to report
struct TryWriter {
    list: Vec<u8>,
    refused: bool,
}

// a TryWriter lent to a serializer
struct Writing<'a>(&'a mut TryWriter);

impl std::io::Write for Writing<'_> {
    #[inline(always)]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.put(buf);
        Ok(buf.len())
    }

    #[inline(always)]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.0.put(buf);
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl TryWriter {
    #[inline(always)]
    fn put(&mut self, buf: &[u8]) {
        if !self.refused {
            if self.list.try_reserve(buf.len()).is_ok() {
                self.list.extend_from_slice(buf);
            } else {
                self.refused = true;
            }
        }
    }

    // a json list's opening or comma, before its entry at
    fn list_next(&mut self, at: usize) {
        self.put(if at == 0 { b"[" } else { b"," });
    }

    // its end, after at entries
    fn list_end(&mut self, at: usize) {
        self.put(if at == 0 { b"[]" } else { b"]" });
    }
}

// value as json, refused where a growth is
fn try_json(value: &impl serde::Serialize) -> Result<String, String> {
    let mut writer = TryWriter {
        list: Vec::new(),
        refused: false,
    };
    serde_json::to_writer(Writing(&mut writer), value).map_err(err_to_str)?;
    let TryWriter { list, refused } = writer;
    if refused {
        drop(list);
        return Err(OUT_OF_MEMORY.into());
    }
    String::from_utf8(list).map_err(err_to_str)
}

// value as json, none where a growth is refused, written in a buffer its rules
// keep from answer to answer, so that only the answer's own string is made, at
// its length
fn try_json_kept<K: PageKind>(
    rules: &CachedRules<K>,
    value: &impl serde::Serialize,
) -> Result<Option<String>, String> {
    let mut taken = Taken::<Vec<u8>>::from(&rules.answers)?;
    let mut writer = TryWriter {
        list: std::mem::take(&mut *taken),
        refused: false,
    };
    let previous_len = writer.list.len();
    writer.list.clear();
    let written = serde_json::to_writer(Writing(&mut writer), value);
    let refused = writer.refused;
    *taken = writer.list;
    // a refused write keeps the room it grew for the smaller answer written in
    // its place.
    if refused {
        return Ok(None);
    }
    let keep = taken.len().max(previous_len);
    if written.is_ok() && taken.capacity() / 2 > keep {
        taken.shrink_to(keep);
    }
    match written {
        Ok(()) => {
            let text = std::str::from_utf8(&taken).map_err(err_to_str)?;
            let mut json = String::new();
            if json.try_reserve_exact(text.len()).is_err() {
                return Ok(None);
            }
            json.push_str(text);
            Ok(Some(json))
        }
        Err(e) => Err(err_to_str(e)),
    }
}

// value as json where a larger answer was refused, written in the room that
// answer grew (which this one fits) and given as the answer itself, so that
// writing it grows nothing; the rules keep no buffer till the next answer
fn json_in_kept_room<K: PageKind>(
    rules: &CachedRules<K>,
    value: &impl serde::Serialize,
) -> Result<String, String> {
    let mut taken = Taken::<Vec<u8>>::from(&rules.answers)?;
    let mut writer = TryWriter {
        list: std::mem::take(&mut *taken),
        refused: false,
    };
    writer.list.clear();
    match serde_json::to_writer(Writing(&mut writer), value) {
        Ok(()) if writer.refused => Err(OUT_OF_MEMORY.into()),
        Ok(()) => String::from_utf8(writer.list).map_err(err_to_str),
        Err(e) => Err(err_to_str(e)),
    }
}

const OUT_OF_MEMORY: &str = "out_of_memory";

// a field the request must give, null among the values it may take
fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    <Option<T> as serde::Deserialize>::deserialize(deserializer)
}

fn decode_json_play<K: PageKind>(play: &kibitzer::JsonPlay) -> Result<movegen::Play, String> {
    if let kibitzer::JsonPlay::Play { word, score, .. } = play {
        if word.contains(&i8::MIN) {
            return Err("invalid blank tile".into());
        }
        if score.checked_mul(equity::SCALE).is_none() {
            return Err("score out of range".into());
        }
    }
    Ok(play.play::<ScorerOf<K>>())
}

fn decode_root_plays<K: PageKind>(
    requested: &[kibitzer::JsonPlay],
    field: &str,
) -> Result<Vec<movegen::Play>, String> {
    let mut plays = Vec::new();
    plays
        .try_reserve_exact(requested.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for (i, play) in requested.iter().enumerate() {
        plays.push(decode_json_play::<K>(play).map_err(|err| format!("{field}[{i}]: {err}"))?);
    }
    Ok(plays)
}

// a cap of these bytes over a page of so many: the page's where it has grown
// past the cap, as a page never gives memory back, so what an endgame or a sim
// freed within it is the next one's to take
fn cap_bytes(cap: usize, page: usize) -> usize {
    cap.max(page)
}

// what a page has made and holds, each under its handle, the last one given
struct Made<T> {
    made: u32,
    live: fash::MyHashMap<u32, T>,
}

impl<T> Made<T> {
    fn hold(&mut self, made: T) -> Result<u32, String> {
        let handle = (self.made.checked_add(1)).ok_or("too many handles given")?;
        self.live.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        self.made = handle;
        self.live.insert(handle, made);
        Ok(handle)
    }
}

// a call X of the page asked in steps: X_new makes the job and gives its
// handle, X_step takes it on, X_free lets it go. The job owns all it reads and
// what it has found; X itself is a job taken to its end
trait Job<K: PageKind>: Sized {
    // X, as its messages name it
    const NAME: &'static str;

    // goes on till done or told to pause (none: till done): X's answer, once
    // it is done
    fn go_on(
        &mut self,
        page: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String>;

    // how far it is, from 0 to 1
    fn walked(&self) -> f64;

    // whether its answer is given and it is held for X_part to read
    fn is_kept(&self) -> bool {
        false
    }

    // the rooms it took given back to the page: done, refused, or freed
    fn let_go(self, page: &Page<K>);
}

// the jobs of one X by handle, none for one that is done and not kept
type Jobs<J> = Made<Option<Box<J>>>;

// how much of its list the last step of a call writes, what is left for X_part
#[derive(serde::Deserialize)]
struct StepCount {
    // the most entries, null for every one
    #[serde(deserialize_with = "nullable")]
    count: Option<usize>,
}

// count entries of a list from the one at from on, or as many as there are
fn part_of<T>(list: &[T], from: u32, count: u32) -> &[T] {
    let from = (from as usize).min(list.len());
    &list[from..from.saturating_add(count as usize).min(list.len())]
}

// what a step may take
#[derive(serde::Deserialize)]
struct StepRequest {
    // the most milliseconds, null for no limit
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
}

impl<K: PageKind> Page<K> {
    // whether a call or a step given these milliseconds is to pause
    fn late(&self, ms: Option<f64>) -> Result<Option<impl Fn() -> bool + Sync + use<K>>, String> {
        let now = self.host.now;
        Ok(deadline_in(ms, &now)?.map(|deadline| move || now() >= deadline))
    }

    // X: a job taken to its end
    fn whole<J: Job<K>>(&self, mut job: J) -> Result<String, String> {
        let answer = job.go_on(self, None);
        job.let_go(self);
        answer?.ok_or_else(|| format!("{}: not done", J::NAME))
    }

    // X_step: {"done":false,"walked"}, or once done {"done":true,"walked":1.0,
    // "answer"}, X's answer. A job that is done and not kept, or that a step
    // refuses, is let go, its handle left for X_free
    fn step_on<J: Job<K>>(
        &self,
        jobs: &std::sync::Mutex<Jobs<J>>,
        handle: u32,
        req_str: &str,
    ) -> Result<String, String> {
        let req = serde_json::from_str::<StepRequest>(req_str).map_err(err_to_str)?;
        let late = self.late(req.ms)?;
        let mut jobs = jobs.lock().map_err(err_to_str)?;
        let held = (jobs.live.get_mut(&handle)).ok_or_else(|| no_job::<K, J>(handle))?;
        let job = (held.as_mut().filter(|job| !job.is_kept()))
            .ok_or_else(|| format!("{} {handle} is done", J::NAME))?;
        let answer = job.go_on(self, late.as_ref().map(|late| late as infer::Pause<'_>));
        if let Ok(None) = answer {
            return Ok(format!(r#"{{"done":false,"walked":{:?}}}"#, job.walked()));
        }
        if (answer.is_err() || !job.is_kept())
            && let Some(job) = held.take()
        {
            job.let_go(self);
        }
        let answer = answer?.unwrap_or_default();
        Ok(format!(r#"{{"done":true,"walked":1.0,"answer":{answer}}}"#))
    }

    // X_free
    fn free_job<J: Job<K>>(
        &self,
        jobs: &std::sync::Mutex<Jobs<J>>,
        handle: u32,
    ) -> Result<(), String> {
        let job = (jobs.lock().map_err(err_to_str)?.live.remove(&handle))
            .ok_or_else(|| no_job::<K, J>(handle))?;
        if let Some(job) = job {
            job.let_go(self);
        }
        Ok(())
    }
}

fn no_job<K: PageKind, J: Job<K>>(handle: u32) -> String {
    format!("{} {handle}: none such, or freed", J::NAME)
}

impl<T> Default for Made<T> {
    fn default() -> Self {
        Self {
            made: 0,
            live: Default::default(),
        }
    }
}
// infer: the leaves the player who just moved may have kept, from that move,
// as wolges's sims infer them: the board before it, the rack of the one who
// watches (empty for one who sees none), the move as a sim takes one (an
// exchange's tiles read only for how many), how far it may fall short of a
// rack's best (fuzz, in points), and how many of the likeliest leaves to list.
// The leaves, weighted to sum to 1 and millions of them at times, stay here
// under a handle sim_new and sim_set take; none when nothing is inferred, as
// when the bag is empty or the move's draw empties it. inferred: the handle of
// the inference of the same player's move before, whose leaves (or racks) the
// rack is then weighed from; null for from any rack, as where that player made
// no move before, or the watcher made an exchange since that no one saw.
// put_back: the tiles the watcher has put back in the bag since that move
#[derive(serde::Deserialize)]
struct InferRequest {
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    leave: String,
    rules: String,
    play: SimPlay,
    fuzz: f64,
    list: usize,
    weigh_passes: bool,
    // tiles the mover is known to have held, null or left out for none
    known_opposing_tiles: Option<Vec<u8>>,
    #[serde(deserialize_with = "nullable")]
    inferred: Option<u32>,
    put_back: Vec<u8>,
    // the most milliseconds, null for no limit; infer's alone
    #[serde(default, deserialize_with = "given")]
    ms: Option<Option<f64>>,
}

// a leave a player may have kept, and its weight
#[derive(Clone, serde::Deserialize, serde::Serialize)]
struct WeightedLeave {
    tiles: Vec<u8>,
    weight: f64,
}

// an inference: its handle, how many leaves it holds, and as many of the
// likeliest as were asked, the likeliest first, those alike in their tiles'
// order
#[derive(serde::Serialize)]
struct InferAnswer<L> {
    handle: u32,
    count: usize,
    leaves: L,
    tiles: Vec<InferTile>,         // one a tile, in tile order (0 the blank)
    stopped: Option<&'static str>, // "time": it ran out, and no leave is held
}

// a tile (its place in the list), what the inference says of it: the chance
// the opponent's rack holds one or more, the rack its kept leave by the
// inference's weights and the rest dealt from the tiles unseen less that leave
// (held), or dealt from the tiles unseen alone (prior)
#[derive(serde::Serialize)]
struct InferTile {
    held: f64,
    prior: f64,
}

// an inference held, which the sims given it share
#[derive(Clone)]
struct Inferred {
    made: inferred::Inferred,
    // the tiles unseen after the move (a count each tile) and the tiles the
    // opponent's rack holds, as infer read them; none for an inference
    // imported without racks
    read_for: Option<(Vec<u8>, usize)>,
    challenged_off: bool, // the move was, so it says nothing of the next
}

// an inference under way, with all it reads: what it was asked, the position
// before the move, what it goes on from, how far it is, and what it has found
struct InferJob<K: PageKind> {
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    game_config: std::sync::Arc<CachedRules<K>>,
    move_generator: K::Moves,
    held: HeldInfer,
    // where the leave table's values are still being read into held
    filling: Option<klv::TallyLeaves>,
    kibitzer: kibitzer::Kibitzer,
    rack: Vec<u8>,
    play: movegen::Play,
    challenged_off: bool,
    // the inference it goes on from, till all of it is in before
    after: Option<Inferred>,
    read_after: usize,
    before: infer::Carried,
    put_back: Vec<u8>,
    known: Vec<u8>,
    fuzz: f64,
    weigh_passes: bool,
    list: usize,
    racks_total: u64,
    partway: infer::Partway,
    weighed: bool,
    leaves: infer::PackedLeaves,
    carried: infer::Carried,
    ending: inferred::Ending,
    made: Option<inferred::Inferred>,
    likeliest: Vec<u32>,
    most: Option<usize>, // the leaves its answer lists, none for list of them
    chances: Vec<(f64, f64)>,
}

// what a handle of infer's stands for; of one made, the places of the
// likeliest leaves too, as many as were asked for
enum Inference<K: PageKind> {
    Begun(Box<InferJob<K>>),
    Made(Inferred, Vec<u32>),
}

// the inferences made and begun, by handle; a handle is never used twice
type Inferences<K> = Made<Inference<K>>;

// a step of infer_step: whether the inference is done; how far the listing of
// the plays that the board lets any rack make has got, from 0 to 1; the racks
// weighed and those there are (0 of each where the move tells nothing); and
// once it is done, infer's answer
#[derive(serde::Serialize)]
struct InferStep<'a> {
    done: bool,
    walked: f64,
    racks: u64,
    racks_total: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    answer: Option<InferAnswer<LeavesAt<'a>>>,
}

fn no_inference(handle: u32) -> String {
    format!("inference {handle}: none such, or freed")
}

// the leaves at these places, each as WeightedLeave, written from where held
struct LeavesAt<'a>(&'a inferred::Inferred, &'a [u32]);

impl serde::Serialize for LeavesAt<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Held<'a> {
            tiles: &'a [u8],
            weight: f64,
        }
        let leaves = &self.0.leaves;
        serializer.collect_seq(self.1.iter().map(|&i| Held {
            tiles: leaves.leave(i as usize),
            weight: leaves.weight(i as usize),
        }))
    }
}

// what InferAnswer tells of an inference but its handle and leaves
struct InferTold {
    most: Option<usize>, // the leaves to list, none for all
    tiles: Vec<InferTile>,
    stopped: Option<&'static str>,
}

impl InferTold {
    fn answer<'a>(
        self,
        handle: u32,
        inferred: &'a Inferred,
        likeliest: &'a [u32],
    ) -> InferAnswer<LeavesAt<'a>> {
        let most = self.most.unwrap_or(usize::MAX).min(likeliest.len());
        InferAnswer {
            handle,
            count: inferred.made.leaves.len(),
            leaves: LeavesAt(&inferred.made, &likeliest[..most]),
            tiles: self.tiles,
            stopped: self.stopped,
        }
    }
}

impl<K: PageKind> InferJob<K> {
    // goes on with the racks, to the end or till told to pause (none: to the
    // end): whether every rack is weighed
    fn walk(&mut self, pause: Option<infer::Pause<'_>>) -> Result<bool, String> {
        let Self {
            kwg,
            klv,
            game_config,
            move_generator,
            held,
            kibitzer,
            rack,
            play,
            before,
            put_back,
            known,
            partway,
            leaves,
            carried,
            ..
        } = self;
        let vocab = movegen::Vocab::bare(&kwg.kwg);
        let board_snapshot =
            movegen::BoardSnapshot::new(&kibitzer.board_tiles, game_config, &vocab, &klv.klv);
        let from = match known.is_empty() {
            true => infer::Held::Kept(before, put_back),
            false => infer::Held::Known(known),
        };
        let options = infer::InferOptions {
            fuzz: self.fuzz,
            threads: 1,
            weigh_passes: self.weigh_passes,
        };
        // after an exchange, what it carries too: the racks its mover may hold
        // now
        let exchange = matches!(play, movegen::Play::Exchange { .. });
        let found = (leaves, exchange.then_some(carried));
        match pause {
            Some(pause) => infer::kept_leaves_carried_in_steps_lean(
                &mut held.tables,
                move_generator,
                &board_snapshot,
                rack,
                (play, from),
                (options, partway, pause),
                found,
            ),
            None => infer::kept_leaves_carried_into_lean(
                &mut held.tables,
                move_generator,
                &board_snapshot,
                rack,
                (play, from),
                options,
                found,
            )
            .map(|()| true),
        }
        .map_err(wolges_err)
    }

    // the inference taken on till it is done or told to pause (none: to the
    // end): once done, the inference as it is held and as infer answers it,
    // its handle left 0
    fn go_on(
        &mut self,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<(Inferred, InferTold)>, String> {
        if let Some(walk) = &mut self.filling {
            if !(self.held.tables).fill_leaves(&self.klv.klv, walk, pause) {
                return Ok(None);
            }
            self.filling = None;
        }
        if let Some(Inferred {
            made,
            read_for: Some((unseen, _)),
            ..
        }) = &self.after
        {
            let read = crate::apart(|| {
                self.before.go_on_from_leaves(
                    &self.held.tables,
                    (&made.leaves, unseen),
                    &mut self.read_after,
                    pause,
                )
            })
            .map_err(wolges_err)?;
            if !read {
                return Ok(None);
            }
        }
        self.after = None;
        if !self.weighed {
            if !self.walk(pause)? {
                return Ok(None);
            }
            self.weighed = true;
        }
        let mut scratch = Vec::new();
        if self.made.is_none() {
            let mut placed_back = Vec::new();
            if self.challenged_off {
                inferred::placed_tiles_of::<ScorerOf<K>>(&self.play, &mut placed_back);
            }
            self.made = (self.ending)
                .make(
                    &self.held.tables,
                    &mut self.leaves,
                    (&self.carried, &placed_back),
                    &mut scratch,
                    pause,
                )
                .map_err(wolges_err)?;
            if self.made.is_some() {
                self.carried = infer::Carried::default();
            }
        }
        let Some(made) = &self.made else {
            return Ok(None);
        };
        let read_for = self.unseen_after();
        if !(self.ending).likeliest(made, self.list, &mut self.likeliest, pause)
            || !(self.ending).tile_chances(
                made,
                (&read_for.0, read_for.1),
                (&mut self.chances, &mut scratch),
                pause,
            )
        {
            return Ok(None);
        }
        Ok(self.made.take().map(|made| self.told(made, read_for, None)))
    }

    // the inference as it is where its time ran out: of no leaves
    fn stopped(&mut self) -> (Inferred, InferTold) {
        let made = inferred::Inferred {
            leaves: Default::default(),
            racks: None,
        };
        let read_for = self.unseen_after();
        made.tile_chances(
            &read_for.0,
            read_for.1,
            (&mut self.chances, &mut Vec::new()),
        );
        self.likeliest.clear();
        self.told(made, read_for, Some("time"))
    }

    // the tiles unseen after the play (those it placed are on the board, but
    // for a play challenged off), and how many of them the rack holds
    fn unseen_after(&self) -> (Vec<u8>, usize) {
        let mut unseen = self.kibitzer.available_tally.clone();
        inferred::unseen_after_of::<ScorerOf<K>>(&mut unseen, &self.play, self.challenged_off);
        let num_unseen = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let rack = (self.game_config.rack_size() as usize).min(num_unseen);
        (unseen, rack)
    }

    fn told(
        &self,
        mut made: inferred::Inferred,
        read_for: (Vec<u8>, usize),
        stopped: Option<&'static str>,
    ) -> (Inferred, InferTold) {
        if let Some(leaves) = std::sync::Arc::get_mut(&mut made.leaves) {
            leaves.say_drawn_from(read_for.0.clone(), read_for.1);
        }
        let told = InferTold {
            most: self.most,
            tiles: (self.chances.iter())
                .map(|&(held, prior)| InferTile { held, prior })
                .collect(),
            stopped,
        };
        let inferred = Inferred {
            made,
            read_for: Some(read_for),
            challenged_off: self.challenged_off,
        };
        (inferred, told)
    }
}

impl<K: PageKind> Page<K> {
    // the leaves inferred, as InferAnswer
    pub fn infer(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<InferRequest>(req_str).map_err(err_to_str)?;
        let ms = match req.ms {
            Some(ms) => ms,
            // left out: refused as a step's is
            None => (serde_json::from_str::<StepRequest>(req_str).map_err(err_to_str)?).ms,
        };
        let late = self.late(ms)?;
        let mut job = self.infer_job(req)?;
        let ended = (job.go_on(late.as_ref().map(|late| late as infer::Pause<'_>)))
            .map(|ended| ended.unwrap_or_else(|| job.stopped()));
        let likeliest = std::mem::take(&mut job.likeliest);
        self.let_go_of_infer(job);
        let (inferred, told) = ended?;
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        let handle = inferences.hold(Inference::Made(inferred, likeliest))?;
        let json = match inferences.live.get(&handle) {
            Some(Inference::Made(inferred, likeliest)) => {
                try_json(&told.answer(handle, inferred, likeliest))
            }
            _ => Err(no_inference(handle)),
        };
        // no one learns the handle of an answer refused
        if json.is_err() {
            inferences.live.remove(&handle);
        }
        json
    }

    // infer_new: an inference as infer takes it (ms not used), its racks left
    // to infer_step; its handle
    pub fn infer_new(&self, req_str: &str) -> Result<u32, String> {
        let req = serde_json::from_str::<InferRequest>(req_str).map_err(err_to_str)?;
        let job = Box::new(self.infer_job(req)?);
        (self.inferences.lock().map_err(err_to_str)?).hold(Inference::Begun(job))
    }

    // an inference begun taken on, for up to ms (none: to its end). Once done
    // its handle is as one that infer gives; an inference that a step refuses
    // is let go. Its last answer lists count of the leaves infer's would
    pub fn infer_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let limit = serde_json::from_str::<StepRequest>(req_str).map_err(err_to_str)?;
        let listed = serde_json::from_str::<StepCount>(req_str).map_err(err_to_str)?;
        let late = self.late(limit.ms)?;
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        let job = match inferences.live.get_mut(&handle) {
            Some(Inference::Begun(job)) => job,
            Some(Inference::Made(..)) => return Err(format!("inference {handle} is done")),
            None => return Err(no_inference(handle)),
        };
        job.most = listed.count;
        let ended = (job.go_on(late.as_ref().map(|late| late as infer::Pause<'_>))).transpose();
        let mut step = InferStep {
            done: false,
            walked: job.partway.walked(),
            racks: job.partway.racks(),
            racks_total: job.racks_total,
            answer: None,
        };
        if let Some(ended) = ended {
            let mut likeliest = Vec::new();
            if let Some(Inference::Begun(mut job)) = inferences.live.remove(&handle) {
                likeliest = std::mem::take(&mut job.likeliest);
                self.let_go_of_infer(*job);
            }
            let (inferred, told) = ended?;
            (inferences.live).insert(handle, Inference::Made(inferred, likeliest));
            step.done = true;
            step.walked = 1.0;
            if let Some(Inference::Made(inferred, likeliest)) = inferences.live.get(&handle) {
                step.answer = Some(told.answer(handle, inferred, likeliest));
            }
        }
        try_json(&step)
    }

    // of the likeliest leaves of an inference that is done, as many as it was
    // asked to list, count of them from the one at from on, as infer lists
    // them, or as many as there are: none past the last
    pub fn infer_part(&self, handle: u32, from: u32, count: u32) -> Result<String, String> {
        match (self.inferences.lock().map_err(err_to_str)?.live).get(&handle) {
            Some(Inference::Made(inferred, likeliest)) => {
                try_json(&LeavesAt(&inferred.made, part_of(likeliest, from, count)))
            }
            Some(Inference::Begun(_)) => Err(format!("inference {handle} is not done")),
            None => Err(no_inference(handle)),
        }
    }

    // an inference asked for, checked, with none of its racks weighed
    fn infer_job(&self, req: InferRequest) -> Result<InferJob<K>, String> {
        let challenged_off = matches!(
            req.play,
            SimPlay::Play {
                challenged_off: true,
                ..
            }
        );
        let Tables {
            kwg,
            klv,
            game_config,
        } = self.tables(&req.lexicon, &req.leave, &req.rules)?;
        let play = req
            .play
            .to_play::<K>()
            .map_err(|err| format!("play: {err}"))?;
        inferred::check_play(&game_config, &play).map_err(wolges_err)?;
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        tally_of(kibitzer.available_tally.len(), "put_back", &req.put_back)?;
        let known = req.known_opposing_tiles.unwrap_or_default();
        let after = match req.inferred {
            Some(handle) => self.goes_on_from(&game_config, handle)?,
            None => None,
        };
        if req.inferred.is_some() && !known.is_empty() {
            return Err("give known_opposing_tiles or inferred, not both".into());
        }
        infer::equity_fuzz(req.fuzz).map_err(wolges_err)?;
        let racks_total = infer::count_racks::<K::Moves>(
            &game_config,
            (&kibitzer.board_tiles, &req.rack),
            (&play, &known),
            req.weigh_passes,
        )
        .map_err(wolges_err)?;
        let (before, after) = match after {
            Some(Inferred {
                made:
                    inferred::Inferred {
                        racks: Some(racks), ..
                    },
                ..
            }) => (racks.carried(), None),
            after => (infer::Carried::default(), after),
        };
        let move_generator = game_config.own_generator()?;
        let (held, filling) = self.take_infer_tables((req.rules, req.leave), &game_config)?;
        Ok(InferJob {
            kwg,
            klv,
            game_config,
            move_generator,
            held,
            filling,
            kibitzer,
            rack: req.rack,
            play,
            challenged_off,
            after,
            read_after: 0,
            before,
            put_back: req.put_back,
            known,
            fuzz: req.fuzz,
            weigh_passes: req.weigh_passes,
            list: req.list,
            racks_total,
            partway: infer::Partway::begin(),
            weighed: false,
            leaves: infer::PackedLeaves::new(),
            carried: infer::Carried::default(),
            ending: Default::default(),
            made: None,
            likeliest: Vec::new(),
            most: None,
            chances: Vec::new(),
        })
    }

    // the inference tables of these rules and this leave table, for a job to
    // hold: the set kept if it is theirs, else one made in its place, whose
    // leaves' worths are filled in from the walk given with it
    fn take_infer_tables(
        &self,
        (rules, leave): (String, String),
        game_config: &game_config::GameConfig,
    ) -> Result<(HeldInfer, Option<klv::TallyLeaves>), String> {
        // the set kept goes before another is made, never two at once
        match self.infer_tables.lock().map_err(err_to_str)?.take() {
            Some(held) if held.rules == rules && held.leave == leave => return Ok((held, None)),
            other => drop(other),
        }
        let (tables, filling) =
            infer::InferTables::unfilled::<K::Moves>(game_config).map_err(wolges_err)?;
        let held = HeldInfer {
            rules,
            leave,
            tables,
        };
        Ok((held, filling))
    }

    // a job's tables kept for the next one; those not filled in, or of a leave
    // table loaded again or evicted since, are let go
    fn give_back_infer_tables(
        &self,
        (held, filling): (HeldInfer, Option<klv::TallyLeaves>),
        klv: &std::sync::Arc<CachedKlv>,
    ) {
        let current = self.klvs.read().is_ok_and(|klvs| {
            (klvs.get(&held.leave)).is_some_and(|loaded| std::sync::Arc::ptr_eq(loaded, klv))
        });
        if current
            && filling.is_none()
            && let Ok(mut kept) = self.infer_tables.lock()
        {
            *kept = Some(held);
        }
    }

    // an inference's tables and generator given back, for the next one
    fn let_go_of_infer(&self, job: InferJob<K>) {
        let InferJob {
            klv,
            game_config,
            move_generator,
            held,
            filling,
            ..
        } = job;
        game_config.give_back(move_generator);
        self.give_back_infer_tables((held, filling), &klv);
    }

    // the inference of this handle, for its player's next move to go on from,
    // none where it says nothing of it; refused where it is of rules with
    // other tiles or a larger rack
    fn goes_on_from(
        &self,
        game_config: &game_config::GameConfig,
        handle: u32,
    ) -> Result<Option<Inferred>, String> {
        let before = (self.inference_of(handle)).map_err(|err| format!("inferred: {err}"))?;
        if K::Moves::infers_by_rack() || before.challenged_off {
            return Ok(None);
        }
        let racks = before.made.racks.as_ref();
        let unseen = match (racks, &before.read_for) {
            (Some(racks), _) => racks.pool(),
            (None, Some((unseen, _))) => unseen,
            (None, None) => {
                return Err(format!(
                    "inferred: inference {handle} was imported without its tiles unseen"
                ));
            }
        };
        let size = match racks {
            Some(racks) => racks.rack_size(),
            None if before.made.leaves.is_empty() => 0,
            None => before.made.leaves.leave(0).len(),
        };
        let alphabet = game_config.alphabet();
        if unseen.len() != usize::from(alphabet.len())
            || (0u8..)
                .zip(unseen)
                .any(|(tile, &count)| count > alphabet.freq(tile))
            || size > usize::from(game_config.rack_size())
        {
            return Err(format!("inferred: inference {handle} is of other rules"));
        }
        Ok(Some(before))
    }

    // an inference let go; a sim given it keeps its leaves
    pub fn infer_free(&self, handle: u32) -> Result<(), String> {
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        match inferences.live.remove(&handle) {
            Some(Inference::Begun(job)) => self.let_go_of_infer(*job),
            Some(Inference::Made(..)) => {}
            None => return Err(no_inference(handle)),
        }
        Ok(())
    }

    // an inference as bytes, for infer_import in another instance: the count
    // of leaves and of their tiles in all (each a u32, little-endian), each
    // leave's length (a byte each), every leave's tiles one after another, and
    // each leave's weight (an f64 each, little-endian), all in the order held;
    // then, after an exchange, the racks its mover may hold now: the byte 1,
    // the rack's size and the count of letters (a byte each), each letter's
    // count unseen (a byte each), the count of racks (a u32, little-endian),
    // and each rack's weight (an f64 each, little-endian), every rack of the
    // rack's size in rank order
    pub fn infer_export(&self, handle: u32) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        (self.inference_of(handle)?.made.write_bytes(&mut bytes)).map_err(wolges_err)?;
        Ok(bytes)
    }

    // infer_export's bytes from the byte from on, this many of them or as many
    // as there are: none past the last
    pub fn infer_export_part(&self, handle: u32, from: u32, count: u32) -> Result<Vec<u8>, String> {
        let made = self.inference_of(handle)?.made;
        let len = made.bytes_len().map_err(wolges_err)?;
        let from = (from as usize).min(len);
        let to = from.saturating_add(count as usize).min(len);
        let mut bytes = Vec::new();
        made.write_part(from..to, &mut bytes).map_err(wolges_err)?;
        Ok(bytes)
    }

    // infer_export's bytes as a new inference here, its handle as infer's,
    // freed by infer_free, an exchange's racks with it where the bytes hold
    // them; bytes that do not add up are refused
    pub fn infer_import(&self, bytes: &[u8]) -> Result<u32, String> {
        let made = inferred::Inferred::from_bytes(bytes).map_err(import_err)?;
        self.hold_import(made)
    }

    fn hold_import(&self, made: inferred::Inferred) -> Result<u32, String> {
        let read_for =
            (made.racks.as_ref()).map(|racks| (racks.pool().to_vec(), racks.rack_size()));
        let inferred = Inferred {
            made,
            read_for,
            challenged_off: false,
        };
        (self.inferences.lock().map_err(err_to_str)?).hold(Inference::Made(inferred, Vec::new()))
    }

    // infer_import_new: infer_import in steps (Job), of its first bytes;
    // infer_import_add gives it those after them, before its first step
    pub fn infer_import_new(&self, bytes: Vec<u8>) -> Result<u32, String> {
        (self.infer_imports.lock().map_err(err_to_str)?).hold(Some(Box::new(InferImportJob {
            bytes,
            reading: None,
        })))
    }

    pub fn infer_import_add(&self, handle: u32, bytes: &[u8]) -> Result<(), String> {
        let mut jobs = self.infer_imports.lock().map_err(err_to_str)?;
        let job =
            (jobs.live.get_mut(&handle)).ok_or_else(|| no_job::<K, InferImportJob>(handle))?;
        match job {
            Some(job) if job.reading.is_none() => {
                (job.bytes.try_reserve(bytes.len())).map_err(|_| OUT_OF_MEMORY)?;
                job.bytes.extend_from_slice(bytes);
                Ok(())
            }
            Some(_) => Err(format!("infer_import {handle} is begun")),
            None => Err(format!("infer_import {handle} is done")),
        }
    }

    // once done, its answer is the new inference's handle
    pub fn infer_import_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.step_on(&self.infer_imports, handle, req_str)
    }

    pub fn infer_import_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.infer_imports, handle)
    }
}

fn import_err(err: error::BoxAnyError) -> String {
    if err.is::<std::collections::TryReserveError>() {
        return OUT_OF_MEMORY.into();
    }
    format!("infer_import: {err}")
}

// an infer_import under way
struct InferImportJob {
    bytes: Vec<u8>,
    reading: Option<inferred::Reading>,
}

impl<K: PageKind> Job<K> for InferImportJob {
    const NAME: &'static str = "infer_import";

    fn go_on(
        &mut self,
        page: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        let reading = match &mut self.reading {
            Some(reading) => reading,
            none => none.insert(inferred::Reading::begin(&self.bytes).map_err(import_err)?),
        };
        match reading.go_on(&self.bytes, pause).map_err(import_err)? {
            Some(made) => page
                .hold_import(made)
                .map(|handle| Some(handle.to_string())),
            None => Ok(None),
        }
    }

    fn walked(&self) -> f64 {
        (self.reading.as_ref()).map_or(0.0, |reading| reading.walked(&self.bytes))
    }

    fn let_go(self, _: &Page<K>) {}
}

// infer_pair: two tiles (the blank is 0, the same tile twice is the chance of
// one or more of it); the tiles unseen after the move (a count each tile) and
// the tiles the opponent's rack holds, each null for what infer read them as
#[derive(serde::Deserialize)]
struct InferPairRequest {
    tiles: [u8; 2],
    #[serde(deserialize_with = "nullable")]
    unseen: Option<Vec<u8>>,
    #[serde(deserialize_with = "nullable")]
    rack: Option<usize>,
}

impl<K: PageKind> Page<K> {
    // an inference's own, by its handle: what it was made for, and the leaves
    // and racks as the wolges inference holds them
    fn inference_of(&self, handle: u32) -> Result<Inferred, String> {
        match (self.inferences.lock().map_err(err_to_str)?.live).get(&handle) {
            Some(Inference::Made(inferred, _)) => Ok(inferred.clone()),
            Some(Inference::Begun(_)) => Err(format!("inference {handle} is not done")),
            None => Err(no_inference(handle)),
        }
    }

    // what an inference says of two tiles together: the chance the opponent's
    // rack holds one or more of each (held), and the chance with the whole
    // rack dealt from the tiles unseen (prior), as InferTile says it of one
    pub fn infer_pair(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.whole(self.infer_pair_job(handle, req_str)?)
    }

    // infer_pair_new: infer_pair in steps (Job)
    pub fn infer_pair_new(&self, handle: u32, req_str: &str) -> Result<u32, String> {
        let job = self.infer_pair_job(handle, req_str)?;
        (self.infer_pairs.lock().map_err(err_to_str)?).hold(Some(Box::new(job)))
    }

    pub fn infer_pair_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.step_on(&self.infer_pairs, handle, req_str)
    }

    pub fn infer_pair_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.infer_pairs, handle)
    }

    fn infer_pair_job(&self, handle: u32, req_str: &str) -> Result<InferPairJob, String> {
        let req = serde_json::from_str::<InferPairRequest>(req_str).map_err(err_to_str)?;
        let Inferred { made, read_for, .. } = self.inference_of(handle)?;
        let missing = || "infer_pair: this inference was imported without its tiles unseen";
        let (read_unseen, read_rack) = read_for.unzip();
        Ok(InferPairJob {
            made,
            unseen: req.unseen.or(read_unseen).ok_or_else(missing)?,
            rack: req.rack.or(read_rack).ok_or_else(missing)?,
            tiles: req.tiles,
            left: Vec::new(),
            paired: Default::default(),
        })
    }
}

// an infer_pair under way
struct InferPairJob {
    made: inferred::Inferred,
    unseen: Vec<u8>,
    rack: usize,
    tiles: [u8; 2],
    left: Vec<u8>,
    paired: inferred::Paired,
}

impl<K: PageKind> Job<K> for InferPairJob {
    const NAME: &'static str = "infer_pair";

    fn go_on(
        &mut self,
        _: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        let [a, b] = self.tiles.map(usize::from);
        let done = (self.made)
            .count_pair(
                (&self.unseen, self.rack),
                (a, b),
                &mut self.left,
                &mut self.paired,
                pause,
            )
            .map_err(wolges_err)?;
        if !done {
            return Ok(None);
        }
        let inferred::Paired { held, prior, .. } = self.paired;
        serde_json::to_string(&InferTile { held, prior })
            .map(Some)
            .map_err(err_to_str)
    }

    fn walked(&self) -> f64 {
        self.paired.at as f64 / self.made.places().max(1) as f64
    }

    fn let_go(self, _: &Page<K>) {}
}

// infer_leave: the tiles of a leave, in any order; the tiles unseen after the
// move, null for what infer read them as
#[derive(serde::Deserialize)]
struct InferLeaveRequest {
    tiles: Vec<u8>,
    #[serde(deserialize_with = "nullable")]
    unseen: Option<Vec<u8>>,
}

// an inference's weight of a leave: its weight, or null with the reason the
// inference holds none ("cannot be made", "wrong size", or "weight 0"); and
// the chance the leave kept holds the tiles, alone or with others (the
// weights of every leave that holds them, summed), of any number of tiles
#[derive(serde::Serialize)]
struct InferLeave {
    weight: Option<f64>,
    reason: Option<&'static str>,
    within: f64,
}

impl<K: PageKind> Page<K> {
    pub fn infer_leave(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.whole(self.infer_leave_job(handle, req_str)?)
    }

    // infer_leave_new: infer_leave in steps (Job)
    pub fn infer_leave_new(&self, handle: u32, req_str: &str) -> Result<u32, String> {
        let job = self.infer_leave_job(handle, req_str)?;
        (self.infer_leaves.lock().map_err(err_to_str)?).hold(Some(Box::new(job)))
    }

    pub fn infer_leave_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        self.step_on(&self.infer_leaves, handle, req_str)
    }

    pub fn infer_leave_free(&self, handle: u32) -> Result<(), String> {
        self.free_job(&self.infer_leaves, handle)
    }

    fn infer_leave_job(&self, handle: u32, req_str: &str) -> Result<InferLeaveJob, String> {
        let req = serde_json::from_str::<InferLeaveRequest>(req_str).map_err(err_to_str)?;
        let Inferred { made, read_for, .. } = self.inference_of(handle)?;
        let unseen = (req.unseen.or(read_for.map(|(unseen, _)| unseen)))
            .ok_or("infer_leave: this inference was imported without its tiles unseen")?;
        let mut tiles = req.tiles;
        tiles.sort_unstable();
        Ok(InferLeaveJob {
            made,
            unseen,
            tiles,
            looking: inferred::Looking::begin(),
        })
    }
}

// an infer_leave under way, its tiles sorted
struct InferLeaveJob {
    made: inferred::Inferred,
    unseen: Vec<u8>,
    tiles: Vec<u8>,
    looking: inferred::Looking,
}

impl<K: PageKind> Job<K> for InferLeaveJob {
    const NAME: &'static str = "infer_leave";

    fn go_on(
        &mut self,
        _: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<Option<String>, String> {
        let Some(found) = (self.made).look_on(&self.tiles, &self.unseen, &mut self.looking, pause)
        else {
            return Ok(None);
        };
        let (weight, reason) = match found {
            inferred::LeaveFound::Weight(weight) => (Some(weight), None),
            inferred::LeaveFound::CannotBeMade => (None, Some("cannot be made")),
            inferred::LeaveFound::WrongSize => (None, Some("wrong size")),
            inferred::LeaveFound::ZeroWeight => (None, Some("weight 0")),
        };
        serde_json::to_string(&InferLeave {
            weight,
            reason,
            within: self.looking.within,
        })
        .map(Some)
        .map_err(err_to_str)
    }

    fn walked(&self) -> f64 {
        self.looking.at as f64 / self.made.leaves.len().max(1) as f64
    }

    fn let_go(self, _: &Page<K>) {}
}

// tiles known to be on the opponent's rack (a request's field what): no more
// than that rack holds, all among the tiles unseen (a tally)
fn check_known(
    what: &str,
    known: &[u8],
    opponent_rack: usize,
    unseen: &[u8],
) -> Result<(), String> {
    opponent::check_known(
        format_args!("{what}"),
        known,
        opponent_rack,
        unseen,
        &mut Vec::new(),
    )
    .map_err(wolges_err)
}

// the fields that say what is known of the opponent's rack, as the library
// takes them
type OpponentFields = (
    Vec<u8>,
    Vec<(Vec<u8>, f64)>,
    Option<(u32, inferred::Inferred)>,
);

impl<K: PageKind> Page<K> {
    // what is known of the opponent's rack from a request's known tiles, its
    // kept leaves, and an inference (by infer's handle): the known tiles, the
    // leaves, and the inference with its handle
    fn opponent_rack_of(
        &self,
        (known, kept, inferred): (Vec<u8>, Vec<WeightedLeave>, Option<u32>),
    ) -> Result<OpponentFields, String> {
        let made = match inferred {
            Some(handle) => {
                let held = (self.inference_of(handle)).map_err(|err| format!("inferred: {err}"))?;
                Some((handle, held.made))
            }
            None => None,
        };
        Ok((
            known,
            kept.into_iter().map(|l| (l.tiles, l.weight)).collect(),
            made,
        ))
    }
}

// threats: what the opponent may play next, by score alone (no leave is read).
// A board, lexicon and rules as analyze takes them; the tiles unseen as unseen
// (a count each tile) or as the rack of the one who watches, not both; what
// the opponent holds as sim_new takes it (one of known, kept (or leaves), and
// inferred; none: a rack's tiles, or all unseen when fewer, dealt from the
// tiles unseen); count, how many best plays to list (none: all); ms, a time to
// run, listing included (none: no limit; threats_new ignores it); seed, for
// the racks drawn when ms runs out; square, [row, col], to list only the plays
// placing a tile there. The tiles the watcher would draw stay unseen, so a
// board with a play on it asks after it.
#[derive(serde::Deserialize)]
struct ThreatsRequest {
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    rules: String,
    #[serde(deserialize_with = "nullable")]
    unseen: Option<Vec<u8>>,
    known: Vec<u8>,
    #[serde(alias = "leaves")]
    kept: Vec<WeightedLeave>,
    #[serde(deserialize_with = "nullable")]
    inferred: Option<u32>,
    #[serde(deserialize_with = "nullable")]
    count: Option<usize>,
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    seed: Option<u64>,
    #[serde(deserialize_with = "nullable")]
    square: Option<[usize; 2]>,
}

// a play the opponent may make as analyze gives one (its score in points).
// tiles: the tiles it places in tile order (0 for a blank). chance: the chance
// the opponent's rack holds them.
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct ThreatPlay<'a, K: PageKind> {
    #[serde(flatten)]
    play: PlayJson<'a, K>,
    tiles: &'a [u8],
    chance: f64,
}

// an empty square. best: the best score in points of a play placing a tile on
// it (0 if none does). chance: the chance the opponent holds a play that does
// and scores that much. expected: the expected score in points of the
// opponent's best play placing a tile on it (a rack with none scores 0).
// reach: the chance the opponent holds any play placing a tile on it.
#[derive(serde::Serialize)]
struct ThreatSquare {
    best: i32,
    chance: f64,
    expected: f64,
    reach: f64,
}

// what the opponent may play, by its rack's chance of holding the tiles.
// exact: false when ms ran out before every rack was counted, every chance and
// expected score then the likeliest racks' exact sums plus an unbiased
// estimate of the rest's from racks drawn among them. plays: the best first
// (those alike in score in placement order).
#[derive(serde::Serialize)]
struct ThreatsAnswer<P, S> {
    racks: usize,       // how many distinct racks it may hold
    count: u64,         // how many plays it may make of the tiles unseen
    expected_best: f64, // its best play's expected score (0 with no play)
    bingo: Option<f64>, // a whole rack's play's chance (null: a short rack)
    covered: f64,       // the chance the racks counted exactly hold
    samples: usize,     // how many racks were drawn
    list_ms: f64,       // the time spent listing plays
    exact: bool,
    walked: f64,
    plays: P,
    squares: S, // row by row; null where a tile is
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    out_of_memory: bool,
}

// a question's answer as threats answers it
fn threats_answer<'a, 'b, K: PageKind>(
    answer: &'a threats::ThreatsAnswer<'b>,
    (rows, cols): (usize, usize),
) -> ThreatsAnswer<ThreatPlaysJson<'a, 'b, K>, ThreatSquaresJson<'a, 'b>> {
    ThreatsAnswer {
        racks: answer.racks,
        count: answer.count,
        expected_best: answer.expected_best,
        bingo: answer.bingo,
        covered: answer.covered,
        samples: answer.samples,
        list_ms: answer.list_ms,
        exact: answer.exact,
        walked: answer.walked,
        plays: ThreatPlaysJson(&answer.plays, PhantomData),
        squares: ThreatSquaresJson {
            squares: &answer.squares,
            rows,
            cols,
        },
        out_of_memory: answer.out_of_memory,
    }
}

struct ThreatPlaysJson<'a, 'b, K>(&'a threats::ThreatPlays<'b>, PhantomData<K>);

impl<K: PageKind> serde::Serialize for ThreatPlaysJson<'_, '_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|play| ThreatPlay::<K> {
            tiles: play.tiles,
            chance: play.chance,
            play: PlayJson::<K>::Play {
                down: play.down,
                lane: play.lane,
                idx: play.idx,
                word: play.word.into(),
                score: play.score,
            },
        }))
    }
}

// a board's squares row by row as ThreatSquare writes each, null where a tile
// is
struct ThreatSquaresJson<'a, 'b> {
    squares: &'a threats::ThreatSquares<'b>,
    rows: usize,
    cols: usize,
}

impl serde::Serialize for ThreatSquaresJson<'_, '_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq((0..self.rows).map(|row| ThreatRow {
            squares: self.squares,
            from: row * self.cols,
            cols: self.cols,
        }))
    }
}

// a row of ThreatSquaresJson, its first square's place on the board at from
struct ThreatRow<'a, 'b> {
    squares: &'a threats::ThreatSquares<'b>,
    from: usize,
    cols: usize,
}

impl serde::Serialize for ThreatRow<'_, '_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq((self.from..self.from + self.cols).map(|at| {
            self.squares.get(at).map(|square| ThreatSquare {
                best: square.best,
                chance: square.chance,
                expected: square.expected,
                reach: square.reach,
            })
        }))
    }
}

// a threats question made and held, with the lexicon it walks on; let go, it
// gives its rules its room (ThreatsRoom) and its generator
struct Threats<K: PageKind> {
    question: Option<threats::Threats<K::Moves>>,
    kwg: std::sync::Arc<CachedKwg>,
    game_config: std::sync::Arc<CachedRules<K>>,
    every_rules: std::sync::Arc<Cache<CachedRules<K>>>,
}

impl<K: PageKind> Drop for Threats<K> {
    fn drop(&mut self) {
        if let Some(question) = self.question.take() {
            keep_threats_room(&self.every_rules, &self.game_config, question.free());
        }
    }
}

// the threats made, by handle; a handle is never used twice
type ThreatsMade<K> = Made<Threats<K>>;

impl<K: PageKind> ThreatsMade<K> {
    fn insert(&mut self, threats: Threats<K>) -> Result<u32, String> {
        let handle = self.made.checked_add(1).ok_or("too many threats made")?;
        self.live.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        self.made = handle;
        self.live.insert(handle, threats);
        Ok(handle)
    }
}

fn no_threats(handle: u32) -> String {
    format!("threats {handle}: none such, or freed")
}

impl<K: PageKind> Page<K> {
    // what threats is asked, every play listed (ms not read)
    fn threats_made(&self, req: ThreatsRequest) -> Result<Threats<K>, String> {
        let kwg = self.kwg(&req.lexicon)?;
        let game_config = self.rules(&req.rules)?;
        self.threats_with(req, kwg, game_config)
    }

    // the one threats room kept across every rules, its own rules' if they
    // keep it, else another's, whose generator (of those rules) is let go; a
    // new one if none is kept
    fn threats_room(&self, rules: &CachedRules<K>) -> Result<ThreatsRoom<K>, String> {
        if let Some(room) = rules.threats_rooms.lock().map_err(err_to_str)?.pop() {
            return Ok(room);
        }
        for other in self.rules.read().map_err(err_to_str)?.values() {
            if let Some(mut room) = other.threats_rooms.lock().map_err(err_to_str)?.pop() {
                room.move_generator = None;
                return Ok(room);
            }
        }
        Ok(threats::ThreatsRoom::new(None))
    }
}

// a threats room given back to its rules, kept there only when they keep none,
// and any other rules' room let go, so that one room is kept across every
// rules
fn keep_threats_room<K: PageKind>(
    every: &Cache<CachedRules<K>>,
    rules: &std::sync::Arc<CachedRules<K>>,
    room: ThreatsRoom<K>,
) {
    if let Ok(all) = every.read() {
        for other in all.values() {
            if !std::sync::Arc::ptr_eq(other, rules)
                && let Ok(mut rooms) = other.threats_rooms.lock()
            {
                rooms.clear();
            }
        }
    }
    keep_room(&rules.threats_rooms, room);
}

impl<K: PageKind> Page<K> {
    // threats_made's question, of these tables
    fn threats_with(
        &self,
        req: ThreatsRequest,
        kwg: std::sync::Arc<CachedKwg>,
        game_config: std::sync::Arc<CachedRules<K>>,
    ) -> Result<Threats<K>, String> {
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        let rack_size = game_config.rack_size() as usize;
        if req.rack.len() > rack_size {
            return Err(format!(
                "rack: max {rack_size} tiles, found {} tiles",
                req.rack.len()
            ));
        }
        let mut room = self.threats_room(&game_config)?;
        let mut kibitzer = kibitzer::Kibitzer::new();
        let made = self.threats_in_room(req, kwg, game_config.clone(), &mut kibitzer, &mut room);
        if made.is_err() {
            // a question refused gives back the room it took, cut as one let
            // go
            room.shrink();
            keep_threats_room(&self.rules, &game_config, room);
        }
        made
    }

    // threats_made's question, made in the room it took, whose buffers it only
    // borrows till every check has passed
    fn threats_in_room(
        &self,
        req: ThreatsRequest,
        kwg: std::sync::Arc<CachedKwg>,
        game_config: std::sync::Arc<CachedRules<K>>,
        kibitzer: &mut kibitzer::Kibitzer,
        room: &mut ThreatsRoom<K>,
    ) -> Result<Threats<K>, String> {
        let alphabet_len = game_config.alphabet().len() as usize;
        let dim = game_config.board_layout().dim();
        let squares = dim.rows as usize * dim.cols as usize;
        kibitzer.available_tally.clear();
        kibitzer.board_tiles.clear();
        if kibitzer
            .available_tally
            .try_reserve_exact(alphabet_len)
            .is_err()
            || kibitzer.board_tiles.try_reserve_exact(squares).is_err()
        {
            return Err(OUT_OF_MEMORY.into());
        }
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        if let Some(unseen) = req.unseen {
            if !req.rack.is_empty() {
                return Err("rack, unseen: give one or the other".into());
            }
            if unseen.len() != alphabet_len {
                return Err(format!(
                    "unseen: a count each of {alphabet_len} tiles, found {} counts",
                    unseen.len()
                ));
            }
            kibitzer.available_tally = unseen;
        }
        if room.move_generator.is_none() {
            room.move_generator = Some(game_config.own_generator()?);
        }
        let seed = req.seed.map_or_else(random_seed, Ok)?;
        let (known, kept, inferred) = self.opponent_rack_of((req.known, req.kept, req.inferred))?;
        let question = threats::Threats::begin(
            &game_config,
            room,
            threats::ThreatsQuestion {
                board_tiles: &kibitzer.board_tiles,
                unseen: &kibitzer.available_tally,
                opponent: opponent::OpponentRack {
                    known,
                    kept,
                    inferred: inferred
                        .as_ref()
                        .map(|(handle, made)| (Some(*handle), made)),
                },
                count: req.count,
                seed: streams::Seed::Short(seed),
            },
        )
        .map_err(wolges_err)?;
        Ok(Threats {
            every_rules: self.rules.clone(),
            question: Some(question),
            kwg,
            game_config,
        })
    }
}

impl<K: PageKind> Threats<K> {
    // what the question is asked, with the tables it walks on
    fn answered<T>(
        &mut self,
        ask: impl FnOnce(
            &mut threats::Threats<K::Moves>,
            &threats::ThreatsTables<'_, kwg::Node24, kwg::Node24>,
        ) -> Result<T, String>,
    ) -> Result<T, String> {
        let vocab = movegen::Vocab::bare(&self.kwg.kwg);
        let tables = threats::ThreatsTables {
            game_config: &self.game_config,
            vocab: &vocab,
            no_leaves: &self.game_config.no_leaves,
        };
        let question = self.question.as_mut().ok_or("threats: none such")?;
        ask(question, &tables)
    }

    // the question answered in one go, as once does with no deadline, else as
    // a step to it does; time: how long, and the deadline
    fn once(
        &mut self,
        (time, square): (Option<(f64, f64)>, Option<[usize; 2]>),
        now: &impl Fn() -> f64,
    ) -> Result<String, String> {
        if let Some((ms, deadline)) = time {
            let step = threats::ThreatsStep {
                half: Some(deadline - ms / 2.0),
                draws: false,
                deadline: Some(deadline),
                stop: None,
                every: None,
                weigh: ms > 0.0,
                count: None,
                square,
            };
            return self.step(step, now);
        }
        let rules = self.game_config.clone();
        self.answered(|question, tables| {
            question.make_racks(None, now).map_err(wolges_err)?;
            let answer = (question.once(tables, (None, square), now)).map_err(wolges_err)?;
            threats_json(&rules, answer)
        })
    }

    // the question stepped as threats_step asks
    fn step(
        &mut self,
        step: threats::ThreatsStep<'_>,
        now: &impl Fn() -> f64,
    ) -> Result<String, String> {
        let rules = self.game_config.clone();
        self.answered(|question, tables| {
            let answer =
                (question.step(tables, step, now, &mut |_, _| Ok(()))).map_err(wolges_err)?;
            threats_json(&rules, answer)
        })
    }
}

// an answer as json, written within the room kept for answers; where there is
// none for its plays, without them and out of memory
fn threats_json<K: PageKind>(
    rules: &CachedRules<K>,
    mut answer: threats::ThreatsAnswer<'_>,
) -> Result<String, String> {
    let dim = rules.board_layout().dim();
    let size = (dim.rows as usize, dim.cols as usize);
    match try_json_kept(rules, &threats_answer::<K>(&answer, size))? {
        Some(json) => Ok(json),
        None => {
            answer.plays.clear();
            answer.out_of_memory = true;
            json_in_kept_room(rules, &threats_answer::<K>(&answer, size))
        }
    }
}

// a time to run, as a request's ms gives it: a deadline from now
fn deadline_in(ms: Option<f64>, now: &impl Fn() -> f64) -> Result<Option<f64>, String> {
    match ms {
        Some(ms) if ms >= 0.0 && ms.is_finite() => Ok(Some(now() + ms)),
        Some(ms) => Err(format!("ms: {ms} is not a time to run")),
        None => Ok(None),
    }
}

impl<K: PageKind> Page<K> {
    // threats in one call: with ms, one threats_step of so long
    pub fn threats(&self, req_str: &str) -> Result<String, String> {
        let now = self.host.now;
        let req = serde_json::from_str::<ThreatsRequest>(req_str).map_err(err_to_str)?;
        let deadline = deadline_in(req.ms, &now)?;
        let (time, square) = (req.ms.zip(deadline), req.square);
        let mut threats = self.threats_made(req)?;
        threats.once((time, square), &now)
    }

    // threats_new: a threats question as threats takes it (ms not read), every
    // play listed now, its racks left to threats_step; its handle
    pub fn threats_new(&self, req_str: &str) -> Result<u32, String> {
        let req = serde_json::from_str::<ThreatsRequest>(req_str).map_err(err_to_str)?;
        let threats = self.threats_made(req)?;
        self.threats.lock().map_err(err_to_str)?.insert(threats)
    }
}

// threats_step: ms, a time to run (none: every rack counted; 0: nothing more
// weighed, the answer from what was). The racks not yet counted counted
// exactly in the first half of it, then racks drawn from those left in the
// rest; the answer as threats gives it, exact once every rack is counted, its
// plays those through square ([row, col]) if given, count of them if given
// (else as many as threats_new was asked for, or all). A question made with a
// count keeps that many plays, so steps may list a few while it works, and
// then as many as that, with nothing walked again; a square's plays go on from
// step to step while the steps ask for the same square
#[derive(serde::Deserialize)]
struct ThreatsStepRequest {
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    count: Option<usize>,
    #[serde(deserialize_with = "nullable")]
    square: Option<[usize; 2]>,
}

impl<K: PageKind> Page<K> {
    pub fn threats_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let now = self.host.now;
        let req = serde_json::from_str::<ThreatsStepRequest>(req_str).map_err(err_to_str)?;
        let deadline = deadline_in(req.ms, &now)?;
        let half = (req.ms.zip(deadline)).map(|(ms, deadline)| deadline - ms / 2.0);
        let weigh = req.ms != Some(0.0);
        let mut made = self.threats.lock().map_err(err_to_str)?;
        let threats = (made.live.get_mut(&handle)).ok_or_else(|| no_threats(handle))?;
        threats.step(
            threats::ThreatsStep {
                half,
                draws: false,
                deadline,
                stop: None,
                every: None,
                weigh,
                count: req.count,
                square: req.square,
            },
            &now,
        )
    }

    // of the plays a threats question keeps (as many as threats_new was asked
    // for, or with a null count as its steps were), every rack counted, count
    // of them from the one at from on, as threats lists them, or as many as
    // there are: none past the last
    pub fn threats_part(&self, handle: u32, from: u32, count: u32) -> Result<String, String> {
        let now = self.host.now;
        let mut made = self.threats.lock().map_err(err_to_str)?;
        let threats = (made.live.get_mut(&handle)).ok_or_else(|| no_threats(handle))?;
        let rules = threats.game_config.clone();
        threats.answered(|question, tables| {
            if !question.is_exact() {
                return Err(format!("threats {handle} is not done"));
            }
            let step = threats::ThreatsStep {
                half: None,
                draws: false,
                deadline: None,
                stop: None,
                every: None,
                weigh: false,
                count: Some(question.num_kept()),
                square: None,
            };
            let mut answer =
                (question.step(tables, step, &now, &mut |_, _| Ok(()))).map_err(wolges_err)?;
            if answer.out_of_memory {
                return Err(OUT_OF_MEMORY.into());
            }
            answer.plays.part(from as usize, count as usize);
            let plays = ThreatPlaysJson::<K>(&answer.plays, PhantomData);
            try_json_kept(&rules, &plays)?.ok_or_else(|| OUT_OF_MEMORY.into())
        })
    }

    // a threats question let go, with the plays and racks it holds
    pub fn threats_free(&self, handle: u32) -> Result<(), String> {
        let mut made = self.threats.lock().map_err(err_to_str)?;
        made.live
            .remove(&handle)
            .map(|_| ())
            .ok_or_else(|| no_threats(handle))
    }
}

#[derive(serde::Deserialize)]
struct NewRequest {
    rack: Vec<u8>,
    board: Vec<Vec<i8>>,
    lexicon: String,
    rules: String,
}

// move ids are indices in this append-only list. Solver handles hold their own
// reference so freeing the shortlist handle cannot invalidate a live solver.
type Shared<K> = Arc<Mutex<Shortlist<K>>>;

struct Shortlist<K: PageKind> {
    rules_name: String,
    rules: Arc<CachedRules<K>>,
    kwg: Arc<CachedKwg>,
    position: game_state::GameState,
    plays: Vec<movegen::Play>,
    first_id_of_hash: fash::MyHashMap<u64, u32>,
}

type Shortlists<K> = Made<Shared<K>>;

fn no_shortlist(handle: u32) -> String {
    format!("shortlist {handle}: none such, or freed")
}

impl<K: PageKind> Page<K> {
    fn shortlist(&self, handle: u32) -> Result<Shared<K>, String> {
        self.shortlists
            .lock()
            .map_err(err_to_str)?
            .live
            .get(&handle)
            .cloned()
            .ok_or_else(|| no_shortlist(handle))
    }

    fn attach_shortlist(
        &self,
        handle: Option<u32>,
        rules: &str,
        kwg: &Arc<CachedKwg>,
        board: &[u8],
        rack: &[u8],
    ) -> Result<Option<Shared<K>>, String> {
        let Some(handle) = handle else {
            return Ok(None);
        };
        let shared = self.shortlist(handle)?;
        let mut sorted = rack.to_vec();
        sorted.sort_unstable();
        {
            let shortlist = shared.lock().map_err(err_to_str)?;
            if rules != shortlist.rules_name
                || !Arc::ptr_eq(kwg, &shortlist.kwg)
                || board != &*shortlist.position.board_tiles
                || sorted != shortlist.position.current_player().rack
            {
                return Err(format!(
                    "shortlist {handle}: position, rules, or lexicon differ"
                ));
            }
        }
        Ok(Some(shared))
    }
}

fn attached<K: PageKind>(shared: &Option<Shared<K>>) -> Result<&Shared<K>, String> {
    shared
        .as_ref()
        .ok_or_else(|| "no shortlist attached".into())
}

impl<K: PageKind> Shortlist<K> {
    fn play(&self, id: u32) -> Result<&movegen::Play, String> {
        self.plays
            .get(id as usize)
            .ok_or_else(|| format!("shortlist move {id}: none such"))
    }
}

fn copy_plays<K: PageKind>(shared: &Shared<K>, ids: &[u32]) -> Result<Vec<movegen::Play>, String> {
    let shortlist = shared.lock().map_err(err_to_str)?;
    let mut plays = Vec::new();
    plays
        .try_reserve_exact(ids.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for &id in ids {
        plays.push(shortlist.play(id)?.clone());
    }
    Ok(plays)
}

impl<K: PageKind> Page<K> {
    pub fn shortlist_new(&self, req_str: &str) -> Result<u32, String> {
        let mut req = serde_json::from_str::<NewRequest>(req_str).map_err(err_to_str)?;
        req.rules = rules_asked::<K>(req_str, req.rules)?;
        let rules = self.rules(&req.rules)?;
        let kwg = self.kwg(&req.lexicon)?;
        if !kwg.fits_alphabet(rules.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        let rack_size = rules.rack_size() as usize;
        if req.rack.len() > rack_size {
            return Err(format!(
                "rack: max {rack_size} tiles, found {} tiles",
                req.rack.len()
            ));
        }
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&rules, &req.rack, &req.board)
            .map_err(wolges_err)?;
        let unseen: usize = kibitzer.available_tally.iter().map(|&n| n as usize).sum();
        let opponent_tiles = (rules.num_players() - 1) as usize * rack_size;
        let mut position = game_state::GameState::new(&rules);
        position.board_tiles.copy_from_slice(&kibitzer.board_tiles);
        req.rack.sort_unstable();
        position.players[0].rack = req.rack;
        position.bag.set_from_iter(std::iter::repeat_n(
            0,
            unseen.saturating_sub(opponent_tiles),
        ));

        let mut shortlists = self.shortlists.lock().map_err(err_to_str)?;
        let handle = shortlists
            .made
            .checked_add(1)
            .ok_or("too many shortlists made")?;
        shortlists.live.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        shortlists.made = handle;
        shortlists.live.insert(
            handle,
            Arc::new(Mutex::new(Shortlist {
                rules_name: req.rules,
                rules,
                kwg,
                position,
                plays: Vec::new(),
                first_id_of_hash: Default::default(),
            })),
        );
        Ok(handle)
    }

    // the entries handed back correspond to the order of the input plays.
    pub fn shortlist_add(&self, handle: u32, plays_str: &str) -> Result<Vec<u32>, String> {
        let requested = serde_json::from_str::<Vec<SimPlay>>(plays_str).map_err(err_to_str)?;
        let shared = self.shortlist(handle)?;
        let mut shortlist = shared.lock().map_err(err_to_str)?;
        let vocab_view = movegen::Vocab::bare(&shortlist.kwg.kwg);
        let snapshot = &movegen::BoardSnapshot::new(
            &shortlist.position.board_tiles,
            &shortlist.rules,
            &vocab_view,
            &shortlist.rules.no_leaves,
        );
        let mut room = Taken::<PlayScoreRoom<K>>::from(&shortlist.rules.play_score_rooms)?;
        let scorer = &mut room.ps;
        let mut plays = Vec::new();
        let mut ids = Vec::new();
        plays
            .try_reserve_exact(requested.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        ids.try_reserve_exact(requested.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for (i, requested) in requested.iter().enumerate() {
            let play = (|| {
                let play = requested.to_play::<K>()?;
                if let movegen::Play::Exchange { tiles } = &play
                    && tiles.len() > shortlist.position.bag.len()
                {
                    return Err("exchange exceeds the tiles in the bag".into());
                }
                let mut play = scorer
                    .validate_play(snapshot, &shortlist.position, &play)
                    .map_err(wolges_err)?
                    .unwrap_or(play);
                if !scorer.words_are_valid(snapshot, &play) {
                    return Err("play makes an invalid word".into());
                }
                let recounted = scorer.compute_score(snapshot, &play);
                if let movegen::Play::Place { score, .. } = &mut play {
                    *score = equity::Equity::new(recounted);
                }
                Ok::<_, String>(play)
            })()
            .map_err(|e| format!("plays[{i}]: {e}"))?;
            plays.push(play);
        }
        drop(room);
        // room for every play to be new, so that adding them cannot stop half
        // done
        if (shortlist.plays.len().checked_add(plays.len()))
            .is_none_or(|len| len > u32::MAX as usize)
        {
            return Err("too many shortlist moves".into());
        }
        let shortlist = &mut *shortlist;
        if shortlist.plays.try_reserve(plays.len()).is_err()
            || shortlist.first_id_of_hash.try_reserve(plays.len()).is_err()
        {
            return Err(OUT_OF_MEMORY.into());
        }
        let hasher = fash::MyHasherDefault::default();
        for play in plays {
            let hash = hasher.hash_one(&play);
            let held = match shortlist.first_id_of_hash.get(&hash) {
                Some(&id) if shortlist.plays[id as usize] == play => Some(id),
                // another play has its hash: it is held if it is found by
                // reading
                Some(_) => (0..)
                    .zip(&shortlist.plays)
                    .find_map(|(id, held)| (*held == play).then_some(id)),
                None => None,
            };
            ids.push(held.unwrap_or_else(|| {
                let id = shortlist.plays.len() as u32;
                shortlist.first_id_of_hash.entry(hash).or_insert(id);
                shortlist.plays.push(play);
                id
            }));
        }
        Ok(ids)
    }

    // read the registered plays, in id order.
    pub fn shortlist_plays(&self, handle: u32) -> Result<String, String> {
        struct Plays<'a, K>(&'a [movegen::Play], PhantomData<K>);
        impl<K: PageKind> serde::Serialize for Plays<'_, K> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().map(PlayJson::<K>::from))
            }
        }
        let shortlist = self.shortlist(handle)?;
        let shortlist = shortlist.lock().map_err(err_to_str)?;
        try_json_kept(&shortlist.rules, &Plays::<K>(&shortlist.plays, PhantomData))?
            .ok_or_else(|| OUT_OF_MEMORY.into())
    }

    pub fn shortlist_free(&self, handle: u32) -> Result<(), String> {
        self.shortlists
            .lock()
            .map_err(err_to_str)?
            .live
            .remove(&handle)
            .map(|_| ())
            .ok_or_else(|| no_shortlist(handle))
    }
}

// sim_new: a position (rack, board, lexicon, leave, rules, each player's score
// in points, the player to move, and the scoreless turns and the passes in a
// row so far; each player's rack size, by default the mover's rack with full
// racks for the others dealt in turn from the tiles unseen while enough are
// left), the tiles known to be on the opponent's rack ([] for none), the plies
// each rollout plays (null for every ply to the game's end; past them, while
// the bag is empty, it plays on to the game's end), the seed its draws come
// from (null for a random one), and, for a sim run in parts, which part of how
// many this is. A new sim holds no candidates.
#[derive(serde::Deserialize)]
struct SimNewRequest {
    #[serde(deserialize_with = "nullable")]
    shortlist: Option<u32>,
    rack: Vec<u8>,
    // the rack is all the mover holds; false, a rack short of a full one is
    // what is known of it while the tiles unseen allow, the rest of it drawn
    // from them on each iteration
    rack_whole: bool,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    leave: String,
    rules: String,
    scores: Vec<i32>,
    turn: u8,
    zero_turns: u16,
    pass_turns: u16,
    known: Vec<u8>,
    #[serde(deserialize_with = "nullable")]
    plies: Option<usize>, // null: every ply to the game's end
    kept: Vec<WeightedLeave>, // the leaves the opponent may hold, as the caller weighs them
    #[serde(deserialize_with = "nullable")]
    inferred: Option<u32>, // an inference's leaves the opponent may hold, by infer's handle
    opponents_pass: bool,     // the mover's opponents pass in a rollout
    #[serde(deserialize_with = "nullable")]
    seed: Option<u64>,
    part: u64,
    parts: u64,
    // the most memory the page may hold while the sim runs, in MiB (none: no
    // cap): the late graph is pruned only where it fits, else the sim walks
    // the lexicon's own, and a step stops, out of memory, once no room is left
    #[serde(deserialize_with = "nullable")]
    max_memory_mb: Option<usize>,
    // the lexicon is already this board's prune (build_kbwg's), taken as it
    // is: never pruned again
    pruned: bool,
    #[serde(deserialize_with = "nullable")]
    positional: Option<String>, // PositionalTerm::parse's text
    #[serde(deserialize_with = "nullable")]
    endgame_search: Option<SimEndgameSearch>,
    #[serde(deserialize_with = "nullable")]
    emptying_search: Option<SimEmptyingSearch>,
    exact_emptying: bool,           // emptying plays valued over every deal
    exact_split: usize,             // every play so, at most as many in the bag
    opponent_unknown: Vec<Vec<u8>>, // words it never forms
    compare_random: bool,           // also rolled with a random rack
    stratified: bool,               // blanks dealt by stratum
}

// a rollout's endgame searched once its bag is empty, plies deep (0: none),
// only where the bag at the decision held at most most_in_bag tiles (null:
// wherever it held any), as simmer::EndgameSearch
#[derive(serde::Deserialize)]
struct SimEndgameSearch {
    plies: u8,
    #[serde(deserialize_with = "nullable")]
    most_in_bag: Option<usize>,
}

// a rollout's move while the bag holds a rack's worth or fewer: of the best
// moves by equity, as many as moves, the one worth the most, one emptying the
// bag valued by a search plies deep (either 0: no such search), as
// simmer::EmptyingSearch
#[derive(serde::Deserialize)]
struct SimEmptyingSearch {
    moves: usize,
    plies: u8,
}

// the rollout policy a sim_new request asks for, each part checked
fn rollout_policy(req: &SimNewRequest) -> Result<simmer::RolloutPolicy, String> {
    let positional = match &req.positional {
        Some(text) => {
            Some(move_picker::PositionalTerm::parse(text).map_err(|e| format!("positional: {e}"))?)
        }
        None => None,
    };
    // a search of 0 plies, or of 0 moves, searches none
    let endgame_search = (req.endgame_search.as_ref()).and_then(|search| {
        Some(simmer::EndgameSearch {
            plies: std::num::NonZeroU8::new(search.plies)?,
            most_in_bag: search.most_in_bag,
        })
    });
    let emptying_search = (req.emptying_search.as_ref()).and_then(|search| {
        Some(simmer::EmptyingSearch {
            moves: std::num::NonZeroUsize::new(search.moves)?,
            plies: std::num::NonZeroU8::new(search.plies)?,
        })
    });
    Ok(simmer::RolloutPolicy {
        positional,
        endgame_search,
        emptying_search,
        exact_emptying: req.exact_emptying,
        exact_split: req.exact_split,
    })
}

// a play as a caller names one to a sim: as play_score takes one, but its
// score may be left out, since the sim counts it again. Other fields are not
// read. A placement gives "bonus" points added to its score (a challenge's, as
// "[and +5]"; 0 for none), and whether it was "challenged_off" the board: then
// it scores nothing, the tiles go back on the rack, and its turn counts as a
// scoreless one.
#[derive(serde::Deserialize)]
#[serde(tag = "action")]
enum SimPlay {
    #[serde(rename = "exchange")]
    Exchange { tiles: Box<[u8]> },
    #[serde(rename = "play")]
    Play {
        down: bool,
        lane: i8,
        idx: i8,
        word: Box<[i8]>,
        bonus: i32,
        challenged_off: bool,
    },
}

impl SimPlay {
    fn to_play<K: PageKind>(&self) -> Result<movegen::Play, String> {
        decode_json_play::<K>(&match self {
            Self::Exchange { tiles } => kibitzer::JsonPlay::Exchange {
                tiles: tiles.clone(),
            },
            Self::Play {
                down,
                lane,
                idx,
                word,
                ..
            } => kibitzer::JsonPlay::Play {
                down: *down,
                lane: *lane,
                idx: *idx,
                word: word.clone(),
                score: 0,
            },
        })
    }
}

// sim_step: at most this many iterations, at most for this many milliseconds,
// or both, whichever ends first; iterations 0 reads the sim without stepping
// it. Whether to prune, said on every step; to prune, every prune_every
// iterations each running candidate behind the leader by prune_z standard
// errors split over the candidates still running, on the iterations both ran,
// is pruned, a chance to win within prune_decided (0 to 1) of 0 or 1 having
// its game decided. And a play each candidate is compared with, on the
// iterations both ran.
#[derive(serde::Deserialize)]
struct SimStepRequest {
    #[serde(deserialize_with = "nullable")]
    iterations: Option<u64>,
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
    prune: bool,
    #[serde(deserialize_with = "nullable")]
    prune_every: Option<u64>,
    #[serde(deserialize_with = "nullable")]
    prune_z: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    prune_decided: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    against: Option<SimPlay>,
    #[serde(deserialize_with = "nullable")]
    against_id: Option<u32>,
    compact: bool,
    // the sim's cap from this step on, in MiB, as sim_new's max_memory_mb
    #[serde(deserialize_with = "nullable")]
    max_memory_mb: Option<usize>,
}

// the pruning a step asks for, each of its settings given and checked; none
// when it asks for none
fn pruning_of(req: &SimStepRequest) -> Result<Option<sim::Pruning>, String> {
    if !req.prune {
        return Ok(None);
    }
    let every = req.prune_every.ok_or("prune_every: required to prune")?;
    let every = std::num::NonZeroU64::new(every).ok_or("prune_every: must be 1 or more")?;
    let z = req.prune_z.ok_or("prune_z: required to prune")?;
    let decided = req
        .prune_decided
        .ok_or("prune_decided: required to prune")?;
    if !(0.0..=1.0).contains(&decided) {
        return Err("prune_decided: must be from 0 to 1".into());
    }
    Ok(Some(sim::Pruning { every, z, decided }))
}

// a sim a caller steps, stops, resumes, and changes, run by the library's sim
// on the move generator's lean arm: the tables it was made with (held here, so
// that evicting their names cannot pull them away), the player to move, the
// most memory it may take, and the order its candidates are read in, kept from
// answer to answer
struct Sim<K: PageKind> {
    start: Option<Box<SimStart<K>>>, // what its first steps have to make
    shortlist: Option<Shared<K>>,
    game_config: std::sync::Arc<CachedRules<K>>,
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    sim: sim::Sim<'static, kwg::Node24, kwg::Node24, K::Moves, true>,
    turn: usize,
    memory: Option<endgame::MemoryLimit>,
    order: Vec<(u64, usize, bool)>,
}

// what a sim's first steps make before any rollout: its graph pruned for the
// board, held for later sims by its lexicon and rules, if given, then that
// graph without the words the opponent does not know
struct SimStart<K: PageKind> {
    job: Option<PruneJob<K>>,
    held_as: Option<(String, String)>,
    unknown: Vec<bites::Bites>,
    theirs: bool,  // whether job makes the opponent's
    refused: bool, // the opponent's had no room
}

impl<K: PageKind> Sim<K> {
    // goes on with what the first steps make: whether all is made, or it was
    // told to pause
    fn start_on(
        &mut self,
        page: &Page<K>,
        pause: Option<infer::Pause<'_>>,
    ) -> Result<bool, String> {
        while let Some(start) = &mut self.start {
            if start.refused {
                return Err(OUT_OF_MEMORY.into());
            }
            let Some(job) = &mut start.job else {
                if start.unknown.is_empty() {
                    self.start = None;
                    continue;
                }
                // the words taken as given: one the lexicon lacks matches
                // nothing
                start.theirs = true;
                start.job = Some(PruneJob::new(
                    (self.game_config.clone(), self.kwg.clone()),
                    &self.sim.game_state.board_tiles,
                    self.memory.clone(),
                    std::mem::take(&mut start.unknown),
                )?);
                continue;
            };
            let built = match job.prune_on(pause)? {
                prune::Pruned::Paused => return Ok(false),
                prune::Pruned::Refused => false,
                prune::Pruned::Built => true,
            };
            let job = start.job.take().filter(|_| built);
            let graph = job.map(PruneJob::graph).transpose()?.flatten();
            match graph {
                Some(graph) if start.theirs => {
                    (self.sim).use_their_words(std::sync::Arc::new(graph));
                }
                Some(graph) => {
                    let kwg = std::sync::Arc::new(CachedKwg::new(graph));
                    if let Some((lexicon, rules)) = start.held_as.take() {
                        let board_tiles = &self.sim.game_state.board_tiles;
                        page.hold_late_kwg(lexicon, rules, board_tiles, &kwg)?;
                    }
                    self.sim.use_words(&movegen::Vocab::bare(&kwg.kwg));
                    self.kwg = kwg;
                }
                None => start.refused = start.theirs,
            }
        }
        Ok(true)
    }
}

impl<K: PageKind> Page<K> {
    // a sim's cap of max_memory_mb, read as an endgame's is
    fn sim_memory(
        &self,
        max_memory_mb: Option<usize>,
    ) -> Result<Option<endgame::MemoryLimit>, String> {
        Ok(max_memory_mb.map(|mb| endgame::MemoryLimit {
            bytes: cap_bytes(mb.saturating_mul(1 << 20), (self.host.size)()),
            held: self.host.held,
            reserved: Some(&RESERVED),
        }))
    }
}

// the sims made, by handle; a handle is never used twice
type Sims<K> = Made<Sim<K>>;

fn no_sim(handle: u32) -> String {
    format!("sim {handle}: none such, or freed")
}

impl<K: PageKind> Sim<K> {
    // a play as the sim holds it, checked and scored as play_score checks and
    // scores it, with its static equity (sim::Sim::held)
    fn held(&mut self, sim_play: &SimPlay) -> Result<sim::HeldPlay, String> {
        let (bonus, challenged_off) = match sim_play {
            SimPlay::Play {
                bonus,
                challenged_off,
                ..
            } => (*bonus, *challenged_off),
            SimPlay::Exchange { .. } => (0, false),
        };
        let play = sim_play.to_play::<K>()?;
        self.sim
            .held(
                &self.game_config,
                &movegen::Vocab::bare(&self.kwg.kwg),
                &self.klv.klv,
                (&play, bonus, challenged_off),
            )
            .map_err(wolges_err)
    }

    // the stream of the candidate a request gives by its play (said as what)
    // or by its id
    fn stream_of(
        &mut self,
        (what, sim_play): (&str, Option<&SimPlay>),
        (what_id, id): (&str, Option<u32>),
    ) -> Result<Option<u64>, String> {
        match (sim_play, id) {
            (Some(_), Some(_)) => Err(format!("give {what} or {what_id}, not both")),
            (Some(sim_play), None) => {
                let held = self.held(sim_play).map_err(|e| format!("{what}: {e}"))?;
                match self.sim.find(&held) {
                    Some((stream, _)) => Ok(Some(stream)),
                    None => Err(format!("{what}: not in the sim")),
                }
            }
            (None, Some(id)) => (self.sim.candidates_in(&mut self.order))
                .find(|c| c.id == Some(id))
                .map(|c| Some(c.stream_id))
                .ok_or_else(|| format!("{what_id}: not in the sim")),
            (None, None) => Ok(None),
        }
    }

    // SimReport as json, after a step of so many iterations and what stopped
    // it, each candidate compared with the one of the stream against, if given
    fn report(
        &mut self,
        (stepped, stop): (u64, sim::SimStop),
        (against, prune_z): (Option<u64>, Option<f64>),
        compact: bool,
    ) -> Result<String, String> {
        let listed = self.sim.listed_plies();
        let read = self.sim.candidates_in(&mut self.order);
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(read.size_hint().0)
            .map_err(|_| OUT_OF_MEMORY)?;
        candidates.extend(read);
        // prune_z split over the candidates rolled out by both arms, as
        // sim_compare splits it over the candidates it compares
        let noise_z = (prune_z.filter(|_| self.sim.has_random()))
            .map(|z| sim::SimFromRandom::noise_z(&candidates, z));
        let sim::SimProgress {
            exact_candidates_done,
            exact_candidates_total,
            exact_deals_done,
            exact_deals_total,
            rollouts_done,
            rollouts_total,
        } = self.sim.progress();
        try_json_kept(
            &self.game_config,
            &SimReport {
                iterations: self.sim.iterations(),
                out_of_memory: self.sim.out_of_memory(),
                stepped,
                stopped: stop.name(),
                noise_z,
                progress: SimProgress {
                    exact_candidates_done,
                    exact_candidates_total,
                    exact_deals_done,
                    exact_deals_total,
                    rollouts_done,
                    rollouts_total,
                },
                candidates: SimCandidatesJson::<K> {
                    position: (
                        &movegen::BoardSnapshot::new(
                            &self.sim.game_state.board_tiles,
                            &self.game_config,
                            &movegen::Vocab::bare(&self.kwg.kwg),
                            &self.klv.klv,
                        ),
                        &self.sim.game_state.current_player().rack,
                    ),
                    kind: PhantomData,
                    candidates: &candidates,
                    compact,
                    listed,
                    weight: self.sim.win_prob_weightage(),
                    other: against.and_then(|stream| {
                        (candidates.iter()).find(|candidate| candidate.stream_id == stream)
                    }),
                    turn: self.turn,
                    num_players: usize::from(self.game_config.num_players()),
                    random: self.sim.has_random(),
                    noise_z,
                },
            },
        )?
        .ok_or_else(|| OUT_OF_MEMORY.into())
    }
}

// a sim's candidates as SimCandidateReport writes each, each written from
// where the sim holds it; other: the candidate compared against
struct SimCandidatesJson<'a, K: PageKind> {
    position: Position<'a>,
    kind: PhantomData<K>,
    candidates: &'a [move_picker::OpenCandidate<'a>],
    compact: bool,
    listed: usize,
    weight: f64,
    other: Option<&'a move_picker::OpenCandidate<'a>>,
    turn: usize, // the player to move
    num_players: usize,
    random: bool, // the sim has a random arm
    noise_z: Option<f64>,
}

impl<K: PageKind> serde::Serialize for SimCandidatesJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.candidates.iter().map(|c| {
            SimCandidateReport {
                change: self.random.then(|| {
                    let change = sim::SimFromRandom::of(c, self.noise_z);
                    SimChangeFromRandom {
                        n: change.n as u64,
                        equity: change.equity,
                        equity_se: change.equity_se,
                        win: change.win,
                        win_se: change.win_se,
                        z: change.z,
                        beyond: change.beyond,
                    }
                }),
                exact: c.exact.is_some(),
                deals: c.exact.map_or(0, |row| row.deals as u64),
                lost: c.exact.map_or(0, |row| row.lost as u64),
                tied: c.exact.map_or(0, |row| row.tied as u64),
                id: c.id.filter(|_| self.compact),
                static_equity: c.id.filter(|_| self.compact).map(|_| c.static_equity),
                play: (!self.compact || c.id.is_none())
                    .then(|| shown::<K>(self.position, (c.play, c.static_equity))),
                challenged_off: c.challenged_off,
                state: c.state.name(),
                pinned: c.pinned,
                n: c.objective.count() as u64,
                win: c.win.into(),
                equity: c.equity.into(),
                spread: c.spread.into(),
                leaves: c.leaves.into(),
                objective: c.objective.into(),
                plies: SimPliesJson {
                    plies: c.plies,
                    listed: self.listed,
                    turn: self.turn,
                    num_players: self.num_players,
                },
                against: self.other.map(|other| {
                    let against = sim::SimAgainst::of(c, other, self.weight);
                    SimAgainst {
                        win: (&against.win).into(),
                        equity: (&against.equity).into(),
                        objective: (&against.objective).into(),
                    }
                }),
            }
        }))
    }
}

// a candidate's first listed plies as SimPlyReport writes each, one no rollout
// has reached yet as an empty one
struct SimPliesJson<'a> {
    plies: &'a [sim::SimPly],
    listed: usize,
    turn: usize,
    num_players: usize,
}

impl serde::Serialize for SimPliesJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let unreached = sim::SimPly::unreached();
        serializer.collect_seq(
            (0..self.listed)
                .map(|i| (i, self.plies.get(i).unwrap_or(&unreached)))
                .map(|(i, ply)| SimPlyReport {
                    n: ply.score.count() as u64,
                    score: (&ply.score).into(),
                    bingo: ply.bingo.mean(),
                    player: sim::ply_player(self.turn, self.num_players, i),
                    lead: (&ply.lead).into(),
                }),
        )
    }
}

// a statistic's mean and sample variance (0 under two samples), with the
// candidate's n enough to merge sims' results: pooled, n is the sum, the mean
// the n-weighted mean, and the variance as Chan's parallel algorithm has it
#[derive(serde::Serialize)]
struct SimStat {
    mean: f64,
    variance: f64,
}

impl From<&stats::Stats> for SimStat {
    fn from(stats: &stats::Stats) -> Self {
        Self {
            mean: stats.mean(),
            variance: stats.variance(),
        }
    }
}

// a statistic over fewer samples than the candidate's rollouts, with its own n
#[derive(serde::Serialize)]
struct SimCountedStat {
    n: u64,
    mean: f64,
    variance: f64,
}

impl From<&stats::Stats> for SimCountedStat {
    fn from(stats: &stats::Stats) -> Self {
        Self {
            n: stats.count() as u64,
            mean: stats.mean(),
            variance: stats.variance(),
        }
    }
}

// a ply of a candidate's rollouts: how many reached it, the score made on it
// (points), the share of them whose play took a whole rack, the player that
// plays it, and the mover's lead from the candidate on through it (points)
#[derive(serde::Serialize)]
struct SimPlyReport {
    n: u64,
    score: SimStat,
    bingo: f64,
    player: usize,
    lead: SimStat,
}

// a candidate less the play compared against, on the iterations both ran: in
// the chance to win, in equity, and in objective
#[derive(serde::Serialize)]
struct SimAgainst {
    win: SimCountedStat,
    equity: SimCountedStat,
    objective: SimCountedStat,
}

// a candidate: its play as analyze lists one (its score recounted, its equity
// the static one), whether it was challenged off (said only when it was),
// where it stands, and its rollouts: their number, chance to win, equity (the
// change in spread in points, the leaves left counted), that equity's two
// parts (spread, the change in spread in points alone; leaves, the mover's
// leave left less the opponent's), objective, and plies (the first the
// opponent's reply); with a play to compare against, itself less that play
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct SimCandidateReport<'a, K: PageKind> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    static_equity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    play: Option<ShownPlay<'a, K>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    challenged_off: bool,
    state: &'static str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pinned: bool,
    n: u64,
    win: SimStat,
    equity: SimStat,
    spread: SimStat,
    leaves: SimStat,
    objective: SimStat,
    plies: SimPliesJson<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    against: Option<SimAgainst>,
    exact: bool, // valued over every deal (exact_emptying, exact_split)
    deals: u64,
    lost: u64,
    tied: u64,
    change: Option<SimChangeFromRandom>, // less the random arm's, paired
}

// a candidate's equity and chance to win, the sim's less the random arm's on
// the n iterations both rolled it out: each the mean of the paired differences
// and its standard error, z, the change in the chance to win over its standard
// error (0 where that error is 0), and whether z is past the step's noise_z
// either way
#[derive(serde::Serialize)]
struct SimChangeFromRandom {
    n: u64,
    equity: f64,
    equity_se: f64,
    win: f64,
    win_se: f64,
    z: f64,
    beyond: bool,
}

// sim_step's answer: the sim's iterations in all and in this step, what
// stopped the step, the step's prune_z split over the candidates with a change
// from the random arm (none without one), and its candidates in the order they
// joined
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct SimReport<'a, K: PageKind> {
    iterations: u64,
    stepped: u64,
    stopped: &'static str,
    noise_z: Option<f64>,
    progress: SimProgress,
    candidates: SimCandidatesJson<'a, K>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    out_of_memory: bool,
}

// how far a step got where it finished no iteration: the candidates whose
// every deal is valued of those to be valued so (exact_emptying,
// exact_split), the
// deals valued of the candidate in the middle of them, and the rollouts done
// of those the running candidates take in the iteration the step stopped in
#[derive(serde::Serialize)]
struct SimProgress {
    exact_candidates_done: u64,
    exact_candidates_total: u64,
    exact_deals_done: u64,
    exact_deals_total: u64,
    rollouts_done: u64,
    rollouts_total: u64,
}

impl<K: PageKind> Page<K> {
    // a new sim's handle
    pub fn sim_new(&self, req_str: &str) -> Result<u32, String> {
        let mut req = serde_json::from_str::<SimNewRequest>(req_str).map_err(err_to_str)?;
        req.rules = rules_asked::<K>(req_str, req.rules)?;
        let policy = rollout_policy(&req)?;
        let Tables {
            kwg,
            klv,
            game_config,
        } = self.tables(&req.lexicon, &req.leave, &req.rules)?;
        let rack_size = usize::from(game_config.rack_size());
        let parts = std::num::NonZeroU64::new(req.parts).ok_or_else(|| {
            format!(
                "part: must be >= 0 and < parts={}, found {}",
                req.parts, req.part
            )
        })?;
        // a request's scores are points; the game keeps millipoints
        let scores = (req.scores.iter())
            .map(|&points| points.checked_mul(equity::SCALE).map(equity::Equity::new))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                format!(
                    "scores: each must be within {} points, found [{}]",
                    i32::MAX / equity::SCALE,
                    error::Joined(&req.scores, ", ")
                )
            })?;

        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        let shortlist = self.attach_shortlist(
            req.shortlist,
            &req.rules,
            &kwg,
            &kibitzer.board_tiles,
            &req.rack,
        )?;
        let board_tiles = &kibitzer.board_tiles;
        let memory = self.sim_memory(req.max_memory_mb)?;
        let mover = if req.rack_whole {
            req.rack.len()
        } else {
            rack_size
        };
        // the graph pruned for the board, and the lexicon the opponent knows
        // (the sim's graph, pruned, without the words it does not know), are
        // made in the sim's first steps
        let mut start = SimStart {
            job: None,
            held_as: None,
            unknown: (req.opponent_unknown.iter())
                .map(|word| word[..].into())
                .collect(),
            theirs: false,
            refused: false,
        };
        let mut kwg = kwg;
        if K::TAKES_GRAPH && !req.pruned && prune::pays(&game_config, board_tiles, mover, 1) {
            let held = match &memory {
                None => self.held_late_kwg(&req.lexicon, &req.rules, board_tiles)?,
                Some(_) => None,
            };
            match held {
                Some(held) => kwg = held,
                // under a cap, pruned within it, not held for later sims, and
                // the lexicon's own where it has not room (the late graph is
                // for speed alone)
                None => {
                    start.held_as = (memory.is_none()).then_some((req.lexicon, req.rules));
                    start.job = Some(PruneJob::new(
                        (game_config.clone(), kwg.clone()),
                        board_tiles,
                        memory.clone(),
                        Vec::new(),
                    )?);
                }
            }
        }
        let seed = req.seed.map_or_else(random_seed, Ok)?;
        let (known, kept, inferred) = self.opponent_rack_of((req.known, req.kept, req.inferred))?;
        let made = sim::Sim::new(
            sim::SimRun {
                game_config: &game_config.game_config,
                vocab: &movegen::Vocab::bare(&kwg.kwg),
                klv: &klv.klv,
                threads: 1,
                policy,
                win_pct_table: None,
                keeps_moves: false,
            },
            sim::SimParams {
                board_tiles,
                rack: &req.rack,
                rack_whole: req.rack_whole,
                scores: &scores,
                turn: req.turn,
                zero_turns: req.zero_turns,
                pass_turns: req.pass_turns,
                opponent: opponent::OpponentRack {
                    known,
                    kept,
                    inferred: inferred
                        .as_ref()
                        .map(|(handle, made)| (Some(*handle), made)),
                },
                plies: req.plies,
                opponents_pass: req.opponents_pass,
                seed: streams::Seed::Short(seed),
                part: req.part,
                parts,
                stratified: req.stratified,
                theirs: None,
                pruned: true,
                random: req.compare_random,
            },
        )
        .map_err(wolges_err)?;
        let sim = Sim {
            start: (start.job.is_some() || !start.unknown.is_empty()).then(|| start.into()),
            shortlist,
            game_config,
            kwg,
            klv,
            sim: made,
            turn: usize::from(req.turn),
            memory,
            order: Vec::new(),
        };

        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let handle = sims.made.checked_add(1).ok_or("too many sims made")?;
        sims.live.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        sims.made = handle;
        sims.live.insert(handle, sim);
        Ok(handle)
    }

    // a step of a sim, as SimReport
    // a step read on now, its rollouts' searches stopped on clock, the same
    // time
    pub fn sim_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let (now, clock) = (self.host.now, self.host.clock);
        let req = serde_json::from_str::<SimStepRequest>(req_str).map_err(err_to_str)?;
        let deadline = match req.ms {
            Some(ms) if ms >= 0.0 && ms.is_finite() => Some(now() + ms),
            Some(ms) => return Err(format!("ms: {ms} is not a time to run")),
            None => None,
        };
        // past what a clock holds, no time stops a search
        let until = (req.ms)
            .and_then(|ms| std::time::Duration::try_from_secs_f64(ms / 1000.0).ok())
            .and_then(|ms| clock().checked_add(ms))
            .map(|until| (clock, until));
        let iterations = match (req.iterations, deadline) {
            (Some(iterations), _) => iterations,
            (None, Some(_)) => u64::MAX,
            (None, None) => 0,
        };
        let pruning = pruning_of(&req)?;
        let memory = self.sim_memory(req.max_memory_mb)?;
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get_mut(&handle).ok_or_else(|| no_sim(handle))?;
        if memory.is_some() {
            sim.memory = memory;
        }
        let late = || deadline.is_some_and(|deadline| now() >= deadline);
        let ready = sim.start_on(self, Some(&late))?;
        // the play to compare against, checked before any step
        let against = sim.stream_of(
            ("against", req.against.as_ref()),
            ("against_id", req.against_id),
        )?;
        let prune = match &pruning {
            Some(pruning) => move_picker::Prune::Every(pruning),
            None => move_picker::Prune::Off,
        };
        let iterations = if ready { iterations } else { 0 };
        let (stepped, stop) = (sim.sim)
            .step::<true>(
                (iterations, prune, sim.memory.clone()),
                (None, until),
                || deadline.is_some_and(|deadline| now() >= deadline),
                &mut |_, _| Ok(std::time::Duration::ZERO),
            )
            .map_err(wolges_err)?;
        let stop = if ready { stop } else { sim::SimStop::Time };
        sim.report((stepped, stop), (against, req.prune_z), req.compact)
    }
}

// sim_top_up: the candidate to roll out on the iterations it missed, by its
// play or by its id (one, the other null), at most this many iterations (null:
// every one it missed), for at most this many milliseconds (null: no time
// limit)
#[derive(serde::Deserialize)]
struct SimTopUpRequest {
    #[serde(deserialize_with = "nullable")]
    play: Option<SimPlay>,
    #[serde(deserialize_with = "nullable")]
    id: Option<u32>,
    #[serde(deserialize_with = "nullable")]
    iterations: Option<u64>,
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
}

// sim_top_up's answer: how many iterations it rolled the candidate out on, how
// many it was still not rolled out on, and what stopped it short
// ("iterations", "time", or "memory"; null where none is left)
#[derive(serde::Serialize)]
struct SimToppedUp {
    rolled: u64,
    left: u64,
    stopped: Option<&'static str>,
}

impl<K: PageKind> Page<K> {
    // a candidate rolled out on the iterations it missed, as SimToppedUp says
    pub fn sim_top_up(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let now = self.host.now;
        let req = serde_json::from_str::<SimTopUpRequest>(req_str).map_err(err_to_str)?;
        let deadline = match req.ms {
            Some(ms) if ms >= 0.0 && ms.is_finite() => Some(now() + ms),
            Some(ms) => return Err(format!("ms: {ms} is not a time to run")),
            None => None,
        };
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get_mut(&handle).ok_or_else(|| no_sim(handle))?;
        let stream = sim
            .stream_of(("play", req.play.as_ref()), ("id", req.id))?
            .ok_or("give play or id")?;
        let late = || deadline.is_some_and(|deadline| now() >= deadline);
        let most = match sim.start_on(self, Some(&late))? {
            true => req.iterations.unwrap_or(u64::MAX),
            false => 0,
        };
        let (rolled, left, stop) = (sim.sim)
            .top_up(stream, most, || {
                deadline.is_some_and(|deadline| now() >= deadline)
            })
            .map_err(wolges_err)?
            .ok_or("not in the sim")?;
        serde_json::to_string(&SimToppedUp {
            rolled,
            left,
            stopped: stop.map(|stop| stop.name()),
        })
        .map_err(err_to_str)
    }
}

const STANDING_ABSENT: u8 = 0;
const STANDING_RUNNING: u8 = 1;
const STANDING_PAUSED: u8 = 2;

// what a change does to each play given
pub enum SimChange {
    Add,
    Remove,
    Pause,
    Resume,
}

impl From<SimChange> for sim::SimChange {
    fn from(change: SimChange) -> Self {
        match change {
            SimChange::Add => Self::Add,
            SimChange::Remove => Self::Remove,
            SimChange::Pause => Self::Pause,
            SimChange::Resume => Self::Resume,
        }
    }
}

// a play a change was given: as the sim holds it, as analyze lists a play,
// whether it was challenged off (said only when it was), and where it stood
// before the change ("absent" if not in the sim)
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct SimChanged<'a, K: PageKind> {
    play: ShownPlay<'a, K>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    challenged_off: bool,
    was: &'static str,
}

impl<K: PageKind> Page<K> {
    // a change to a sim's candidates: every play given is checked first, and
    // one that is no play here refuses the whole change, naming it; then each
    // changes as it can, one that cannot left as it is
    pub fn sim_change(
        &self,
        handle: u32,
        plays_str: &str,
        change: impl Into<sim::SimChange>,
    ) -> Result<String, String> {
        let change = change.into();
        let sim_plays = serde_json::from_str::<Vec<SimPlay>>(plays_str).map_err(err_to_str)?;
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get_mut(&handle).ok_or_else(|| no_sim(handle))?;
        let held = (sim_plays.iter().enumerate())
            .map(|(i, sim_play)| sim.held(sim_play).map_err(|e| format!("plays[{i}]: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let board_tiles = sim.sim.game_state.board_tiles.clone();
        let vocab = movegen::Vocab::bare(&sim.kwg.kwg);
        let board_snapshot =
            &movegen::BoardSnapshot::new(&board_tiles, &sim.game_config, &vocab, &sim.klv.klv);
        let mut answer = Vec::with_capacity(held.len());
        if matches!(change, sim::SimChange::Add | sim::SimChange::Pin)
            && !sim.sim.room_for_plays(held.len())
        {
            return Err(OUT_OF_MEMORY.into());
        }
        for held in &held {
            let (stream, was) = match sim.sim.find(held) {
                Some((stream, state)) => (Some(stream), state.name()),
                None => (None, "absent"),
            };
            let play = (&held.play, held.challenged_off, held.static_equity);
            sim.sim.change_at(&change, stream, None, play);
            answer.push(SimChanged {
                play: shown::<K>(
                    (board_snapshot, &sim.sim.game_state.current_player().rack),
                    (&held.play, held.static_equity),
                ),
                challenged_off: held.challenged_off,
                was,
            });
        }
        serde_json::to_string(&answer).map_err(err_to_str)
    }

    // return the previous state of each id in request order, from 0 for absent
    // to 3 for pruned. Check all the ids before making any change.
    pub fn sim_change_ids(
        &self,
        handle: u32,
        ids: &[u32],
        change: impl Into<sim::SimChange>,
    ) -> Result<Vec<u8>, String> {
        let change = change.into();
        use std::hash::BuildHasher;
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get_mut(&handle).ok_or_else(|| no_sim(handle))?;
        let shared = attached(&sim.shortlist)?.clone();
        let shortlist = shared.lock().map_err(err_to_str)?;
        for &id in ids {
            shortlist.play(id)?;
        }
        // each candidate's stream and where it stands, by its id, and the
        // first added by play (no id, not challenged off) by its play's hash,
        // made once a call
        let read = sim.sim.candidates_in(&mut sim.order);
        let places = read.size_hint().0 + ids.len();
        let hasher = fash::MyHasherDefault::default();
        let mut before = Vec::new();
        let mut by_id = fash::MyHashMap::<u32, (u64, u8)>::default();
        let mut by_hash = fash::MyHashMap::<u64, (u64, u8, &movegen::Play)>::default();
        let mut others = Vec::new();
        let mut streams = Vec::new();
        if before.try_reserve_exact(ids.len()).is_err()
            || by_id.try_reserve(places).is_err()
            || by_hash.try_reserve(places).is_err()
            || streams.try_reserve_exact(ids.len()).is_err()
        {
            return Err(OUT_OF_MEMORY.into());
        }
        for c in read {
            let standing = match c.state {
                sim::SimState::Running => 1,
                sim::SimState::Paused => 2,
                sim::SimState::Pruned => 3,
            };
            let at = (c.stream_id, standing);
            match c.id {
                Some(id) => {
                    by_id.entry(id).or_insert(at);
                }
                None if !c.challenged_off => match by_hash.entry(hasher.hash_one(c.play)) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert((at.0, at.1, c.play));
                    }
                    std::collections::hash_map::Entry::Occupied(_) => {
                        if others.try_reserve(1).is_err() {
                            return Err(OUT_OF_MEMORY.into());
                        }
                        others.push((at, c.play));
                    }
                },
                None => {}
            }
        }
        let mut named = Vec::new();
        for &id in ids {
            let play = shortlist.play(id)?;
            let of_play = (by_hash.get(&hasher.hash_one(play)))
                .filter(|(.., held)| *held == play)
                .map(|&(stream, standing, _)| (stream, standing))
                .or_else(|| {
                    (others.iter())
                        .find(|(_, held)| *held == play)
                        .map(|&(at, _)| at)
                });
            if let Some(at) = of_play {
                let known = by_id.get(&id).copied();
                if known.is_none_or(|known| at.0 < known.0) {
                    by_id.insert(id, at);
                    if named.try_reserve(1).is_err() {
                        return Err(OUT_OF_MEMORY.into());
                    }
                    named.push((at.0, id));
                }
            }
        }
        drop((by_hash, others));
        for (stream, id) in named {
            sim.sim.give_id(stream, id);
        }
        let adds = matches!(change, sim::SimChange::Add | sim::SimChange::Pin);
        let pin = matches!(change, sim::SimChange::Pin);
        let vocab = movegen::Vocab::bare(&sim.kwg.kwg);
        for &id in ids {
            let Some((stream, standing)) = by_id.get(&id).copied() else {
                before.push(0);
                if adds {
                    let play = shortlist.play(id)?;
                    let score = match play {
                        movegen::Play::Place { score, .. } => score.raw(),
                        movegen::Play::Exchange { .. } => 0,
                    };
                    let static_equity = (sim.sim)
                        .static_equity(&sim.game_config, &vocab, &sim.klv.klv, (play, score))
                        .map_err(wolges_err)?;
                    if !sim.sim.room_for_plays(1) {
                        return Err(OUT_OF_MEMORY.into());
                    }
                    let stream = sim.sim.add(Some(id), (play, false, static_equity), pin);
                    by_id.insert(id, (stream, 1));
                }
                continue;
            };
            before.push(standing);
            streams.push(stream);
            match change {
                sim::SimChange::Remove => {
                    by_id.remove(&id);
                }
                sim::SimChange::Pause => {
                    by_id.insert(id, (stream, 2));
                }
                sim::SimChange::Resume => {
                    by_id.insert(id, (stream, 1));
                }
                sim::SimChange::Pin if standing == 3 => {
                    by_id.insert(id, (stream, 1));
                }
                sim::SimChange::Add | sim::SimChange::Pin | sim::SimChange::Unpin => {}
            }
        }
        sim.sim.change_all(&change, &mut streams);
        Ok(before)
    }
}

// sim_compare: the pruning z the two sims' steps are given (prune_z), which
// the comparison splits over the candidates it compares as a step splits it
// over those running, to tell a change beyond both sims' noise
#[derive(serde::Deserialize)]
struct SimCompareRequest {
    prune_z: f64,
}

// a statistic of one sim less the same of the other: the change in its mean,
// that change's standard error (the two sims' samples taken apart), their
// quotient (none where the error is 0), and whether that quotient is beyond
// the split z either way
#[derive(serde::Serialize)]
struct SimDiff {
    change: f64,
    error: f64,
    z: Option<f64>,
    beyond: bool,
}

impl SimDiff {
    fn of(mine: &stats::Stats, others: &stats::Stats, noise_z: f64) -> Self {
        let sim::SimDiff {
            change,
            error,
            z,
            beyond,
        } = sim::SimDiff::of(mine, others, noise_z);
        Self {
            change,
            error,
            z,
            beyond,
        }
    }
}

// a candidate of both sims: named as sim_step names it uncompact, and its
// chance to win and equity in the first sim less in the second
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct SimCompared<'a, K: PageKind> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u32>,
    play: ShownPlay<'a, K>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    challenged_off: bool,
    win: SimDiff,
    equity: SimDiff,
}

// sim_compare's answer: the z a change must pass, and each candidate of the
// first sim the second holds too, in the first's order
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct SimComparison<'a, K: PageKind> {
    noise_z: f64,
    candidates: SimComparedJson<'a, K>,
}

// sim_compare's candidates, each as SimCompared, written from the two sims
struct SimComparedJson<'a, K: PageKind> {
    position: Position<'a>,
    kind: PhantomData<K>,
    ours: &'a [move_picker::OpenCandidate<'a>],
    theirs: &'a [move_picker::OpenCandidate<'a>],
    noise_z: f64,
}

impl<K: PageKind> serde::Serialize for SimComparedJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let noise_z = self.noise_z;
        serializer.collect_seq(
            sim::shared(self.ours, self.theirs).map(|(c, o)| SimCompared {
                id: c.id,
                play: shown::<K>(self.position, (c.play, c.static_equity)),
                challenged_off: c.challenged_off,
                win: SimDiff::of(c.win, o.win, noise_z),
                equity: SimDiff::of(c.equity, o.equity, noise_z),
            }),
        )
    }
}

impl<K: PageKind> Page<K> {
    // two sims' shared candidates compared, as a page compares a sim with the
    // opponent's leave inferred to one with the opponent's racks random: the
    // same position, list, and pins, each sim stepped as it is
    pub fn sim_compare(&self, handle: u32, other: u32, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<SimCompareRequest>(req_str).map_err(err_to_str)?;
        let sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get(&handle).ok_or_else(|| no_sim(handle))?;
        let theirs = sims.live.get(&other).ok_or_else(|| no_sim(other))?;
        let (mut our_order, mut their_order) = (Vec::new(), Vec::new());
        let ours = &sim.sim.candidates_in(&mut our_order).collect::<Vec<_>>()[..];
        let theirs = &(theirs.sim.candidates_in(&mut their_order)).collect::<Vec<_>>()[..];
        let shared = sim::shared(ours, theirs).count();
        let noise_z = move_picker::z_among(req.prune_z, shared);
        serde_json::to_string(&SimComparison {
            noise_z,
            candidates: SimComparedJson::<K> {
                position: (
                    &movegen::BoardSnapshot::new(
                        &sim.sim.game_state.board_tiles,
                        &sim.game_config,
                        &movegen::Vocab::bare(&sim.kwg.kwg),
                        &sim.klv.klv,
                    ),
                    &sim.sim.game_state.current_player().rack,
                ),
                kind: PhantomData,
                ours,
                theirs,
                noise_z,
            },
        })
        .map_err(err_to_str)
    }
}

// sim_set: a change to a live sim's plies or to what the opponent holds, each
// as sim_new takes it (one left out stays as it was); the results so far stay,
// and the change counts from the next iteration on
#[derive(serde::Deserialize)]
struct SimSetRequest {
    #[serde(default, deserialize_with = "given")]
    plies: Option<Option<usize>>, // null: every ply to the game's end
    known: Option<Vec<u8>>,
    kept: Option<Vec<WeightedLeave>>,
    inferred: Option<u32>,
}

// a field given, null among the values it may take; one left out takes its
// default
fn given<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

impl<K: PageKind> Page<K> {
    // the sim after its change, as SimReport
    pub fn sim_set(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<SimSetRequest>(req_str).map_err(err_to_str)?;
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        let sim = sims.live.get_mut(&handle).ok_or_else(|| no_sim(handle))?;
        let made = if req.known.is_some() || req.kept.is_some() || req.inferred.is_some() {
            Some(self.opponent_rack_of((
                req.known.unwrap_or_default(),
                req.kept.unwrap_or_default(),
                req.inferred,
            ))?)
        } else {
            None
        };
        let (held, inferred) = match made {
            Some((known, kept, inferred)) => (Some((known, kept)), inferred),
            None => (None, None),
        };
        let opponent = held.map(|(known, kept)| opponent::OpponentRack {
            known,
            kept,
            inferred: inferred
                .as_ref()
                .map(|(handle, made)| (Some(*handle), made)),
        });
        sim.sim
            .set(&sim.game_config, req.plies, opponent)
            .map_err(wolges_err)?;
        sim.report((0, sim::SimStop::Iterations), (None, None), false)
    }

    // a sim let go, with the tables it holds
    pub fn sim_free(&self, handle: u32) -> Result<(), String> {
        let mut sims = self.sims.lock().map_err(err_to_str)?;
        sims.live
            .remove(&handle)
            .map(|_| ())
            .ok_or_else(|| no_sim(handle))
    }
}

// endgame_new: a position (rack, board, lexicon, rules, each player's score in
// points, the player to move, and the scoreless turns and the passes in a row
// so far), and the most memory the page may hold while it solves, in MiB. With
// none (null), the solver's table grows until the page refuses it more; a
// caller whose page may be refused sooner than it can cope with (a phone's
// browser) gives one. With a tile in the bag the rack is full and the position
// holds the tiles known to be on the opponent's rack ([] for none); with two
// or more, the model and the exchanges below are the position's too
#[derive(serde::Deserialize)]
struct EndgameNewRequest {
    #[serde(deserialize_with = "nullable")]
    shortlist: Option<u32>,
    #[serde(deserialize_with = "nullable")]
    root_ids: Option<Vec<u32>>,
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    lexicon: String,
    rules: String,
    scores: Vec<i32>,
    turn: u8,
    zero_turns: u16,
    pass_turns: u16,
    known: Vec<u8>,
    #[serde(deserialize_with = "nullable")]
    max_memory_mb: Option<usize>,
    #[serde(deserialize_with = "nullable")]
    root_moves: Option<Vec<kibitzer::JsonPlay>>,
    // the solver's table from the start, in MiB (none or 0: it grows from one
    // bucket), held to half of max_memory_mb, as a growing table holds its old
    // buckets beside the new ones
    #[serde(deserialize_with = "nullable")]
    reserve_mb: Option<usize>,
    // the lexicon is already this board's prune (build_kbwg's), taken as it
    // is: never pruned again
    pruned: bool,
    // with a tile in the bag: what each player knows once the first move is
    // made ("info_sets", "determinized", "random_draws", "adversarial", or
    // "cooperative", wolges's PegModel; no default), and with two tiles or
    // more the exchanges each player has made
    #[serde(deserialize_with = "nullable")]
    model: Option<String>,
    #[serde(deserialize_with = "nullable")]
    exchanges: Option<[i16; 2]>,
    // with a tile in the bag, how many tiles the mover holds more than rack,
    // which no one knows, taken off the tiles the mover cannot see as the
    // opponent's are (0: the rack is full)
    mover_unknown: usize,
    // an endgame whose table this one takes, and its graph when this board
    // holds every tile of its board, the bag empty or not in either
    #[serde(deserialize_with = "nullable")]
    warm_from: Option<u32>,
    // with two tiles or more in the bag, part k of n: the search values only
    // the splits whose index is k mod n, so n endgames (a page's workers), one
    // a part, value every split between them once; each candidate's draws of
    // all n, weighed by their counts, are the whole search's
    #[serde(deserialize_with = "nullable")]
    part: Option<[usize; 2]>,
    // with two tiles or more in the bag, whether the search's early passes
    // value every move fast by its equity where a line still leaves tiles in
    // the bag (each such value an estimate, the answer then not exact), later
    // passes refining them to exact; off unless asked
    estimates: bool,
    #[serde(deserialize_with = "nullable")]
    cuts: Option<bool>,
}

// endgame_step: at most this many milliseconds (none: no limit); 0 reads the
// last answer. With an empty bag, first_moves_ms asks for every first move's
// value too, on the table the steps kept, in at most that many milliseconds
// more. With two tiles or more in the bag, draws_of asks for the draws of the
// candidate it names (DrawsOf). brief asks for the answer's state alone: no
// candidates, draws, tiles, or line, unless draws_of or candidates_range asks.
// candidates_range [from, to] gives only the candidates from the first to
// before the second (each past the last read as the last) and
// candidates_total, how many there are in all, and the candidate draws_of
// names, when it is not among them, as drawn; the search is the same
#[derive(serde::Deserialize)]
struct EndgameStepRequest {
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    priority: Option<Vec<kibitzer::JsonPlay>>,
    #[serde(deserialize_with = "nullable")]
    first_moves_ms: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    draws_of: Option<DrawsOf>,
    // with draws_of, its rows from the first given to before the second
    #[serde(deserialize_with = "nullable")]
    draws_range: Option<[usize; 2]>,
    // with draws_of, each row's drawn from the first given to before the
    // second
    #[serde(deserialize_with = "nullable")]
    drawn_range: Option<[usize; 2]>,
    #[serde(deserialize_with = "nullable")]
    candidates_range: Option<[usize; 2]>,
    brief: bool,
}

// the candidate draws_of names, as read before the step's solve: its index, or
// its play with the id or the JSON that named it
enum DrawsNamed {
    Index(usize),
    Id(u32, movegen::Play),
    Play(String, movegen::Play),
}

// the candidate draws_of names, by one of these
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum DrawsOf {
    // its index in the answer's candidates
    Index(usize),
    Id { id: u32 },
    // its play, as a candidate's play reads
    Play(kibitzer::JsonPlay),
}

// endgame_step's answer with only some of its candidates, the count of all,
// and the candidate draws_of names when it is not among them
#[derive(serde::Serialize)]
struct EndgamePage<'a, C> {
    #[serde(flatten)]
    answer: EndgameWritten<'a, C>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidates_total: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drawn: Option<EndgameDrawn>,
}

// a candidate with its draws, outside the candidates a page lists, and its
// index in them all
#[derive(serde::Serialize)]
struct EndgameDrawn {
    index: usize,
    #[serde(flatten)]
    candidate: EndgameCandidate,
}

// an answer as JSON with only the candidates it holds in the range
fn page_json(answer: &EndgameAnswer, range: [usize; 2]) -> Result<String, String> {
    let all = answer.candidates.as_deref();
    let [from, to] = range.map(|at| at.min(all.map_or(0, <[_]>::len)));
    try_json(&EndgamePage {
        answer: answer.with(all.map(|all| &all[from..to.max(from)])),
        candidates_total: all.map(<[_]>::len),
        drawn: None,
    })
}

// endgame_step's answer when brief: its fields of the state, as they are
#[derive(serde::Serialize)]
struct EndgameBrief<'a> {
    bag: usize,
    steps: u64,
    nodes: u64,
    exact: bool,
    play: &'a Option<kibitzer::JsonPlay>,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<f64>,
    spread: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    win: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    endgames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    moves: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_in_progress: Option<Option<i8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    part: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_of_memory_in: Option<&'static str>,
    stopped: Option<&'static str>,
}

// a ply of an endgame's line: the play, and its mover's gain on the other from
// there to the game's end, in points
#[derive(serde::Serialize)]
struct EndgamePly {
    play: kibitzer::JsonPlay,
    value: f64,
}

// tiles the bag may hold: the deals that give them, the play's gain if they
// are the bag's, in points, and its chance to win then; with the random_draws
// model, the tiles the play then draws, each draw with the same (drawn: its
// deals within the set, its gain, its chance)
#[derive(serde::Serialize)]
struct EndgameBagDraw {
    tiles: Vec<u8>,
    #[serde(serialize_with = "exact_count")]
    count: endgame::BigInt,
    value: f64,
    win: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    drawn: Vec<EndgameBagDraw>,
    // of a set under draws_of: how many draws its whole drawn holds
    // (drawn_range pages them)
    #[serde(skip_serializing_if = "Option::is_none")]
    drawn_total: Option<usize>,
}

// a play the search valued: the share of the deals it wins (a tie counted
// half; with an empty bag, 1, a half, or 0 by the lead it ends with) and its
// mean gain, in points; with one tile in the bag, its gain for each tile the
// bag may be; with two or more, for each set it may hold; and whether its
// value is exact
#[derive(serde::Serialize)]
struct EndgameCandidate {
    play: kibitzer::JsonPlay,
    win: Option<f64>,
    value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    draws: Option<Vec<EndgameBagDraw>>,
    // with two or more in the bag, the deals its draws count
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "exact_count_of"
    )]
    deals: Option<endgame::BigInt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    won: Option<Option<f64>>, // of those, the deals won, a tie counted half
    // with two or more in the bag, the bag orders, the orders the bag may be
    // drawn in over those deals (EndgameSolver's PegBagProgress::bag_orders),
    // and of those, the bag orders it wins, a tie counted half (null until
    // valued)
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "exact_count_of"
    )]
    bag_orders: Option<endgame::BigInt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bag_orders_won: Option<Option<f64>>,
    // under a reply model (adversarial, cooperative), both walked at once: of
    // the bag orders, those it wins under each, a tie counted half (null until
    // valued)
    #[serde(skip_serializing_if = "Option::is_none")]
    bag_orders_won_adversarial: Option<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bag_orders_won_cooperative: Option<Option<f64>>,
    // those orders as the exact whole numbers they are twice (a win two, a tie
    // one), null until valued
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "exact_count_of_valued"
    )]
    bag_orders_won_adversarial_halves: Option<Option<endgame::BigInt>>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "exact_count_of_valued"
    )]
    bag_orders_won_cooperative_halves: Option<Option<endgame::BigInt>>,
    // with draws_of: the rows its whole draws hold (draws_range pages them)
    #[serde(skip_serializing_if = "Option::is_none")]
    draws_total: Option<usize>,
    exact: bool,
    // the bag search stopped valuing it once it could not win as often as the
    // best, or as often but by no more: win is then its most, value null
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    cut: bool,
}

// a count written as the exact number it is
fn exact_count<S: serde::Serializer>(
    count: &endgame::BigInt,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match count.to_i128() {
        Some(count) => serializer.serialize_i128(count),
        None => exact_count_wide(count, serializer),
    }
}

#[cold]
fn exact_count_wide<S: serde::Serializer>(
    count: &endgame::BigInt,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::Serialize;
    serde_json::value::RawValue::from_string(count.to_string())
        .map_err(serde::ser::Error::custom)?
        .serialize(serializer)
}

fn exact_count_of<S: serde::Serializer>(
    count: &Option<endgame::BigInt>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match count {
        Some(count) => exact_count(count, serializer),
        None => serializer.serialize_none(),
    }
}

fn exact_count_of_valued<S: serde::Serializer>(
    count: &Option<Option<endgame::BigInt>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match count {
        Some(Some(count)) => exact_count(count, serializer),
        _ => serializer.serialize_none(),
    }
}

// a move's splits with two or more in the bag, as the page reads them, each
// with the draws the move makes there where the model has them
fn bag_draws(
    rows: endgame::PegBagRows,
    lead: f64,
    drawn_range: Option<[usize; 2]>,
) -> Vec<EndgameBagDraw> {
    (rows.hypotheses.into_iter().zip(rows.wins).zip(rows.draws))
        .map(|(((tiles, count, margin), win), draws)| {
            let total = draws.len();
            let [from, to] = drawn_range.unwrap_or([0, total]).map(|at| at.min(total));
            EndgameBagDraw {
                tiles,
                count,
                value: points(margin) - lead,
                win,
                drawn: (draws.into_iter())
                    .skip(from)
                    .take(to.saturating_sub(from))
                    .map(|draw| EndgameBagDraw {
                        tiles: draw.tiles,
                        count: draw.ways,
                        value: points(draw.margin) - lead,
                        win: draw.win,
                        drawn: Vec::new(),
                        drawn_total: None,
                    })
                    .collect(),
                drawn_total: Some(total),
            }
        })
        .collect()
}

// endgame_step's answer: the bag's tiles, the steps that solved and the nodes
// they searched, whether the answer is the endgame's own (the solve finished),
// the play to make and its gain for the side to move to the game's end (none
// before a step solved), and the lead it then ends with, in points; with an
// empty bag the depth searched and the line; with tiles in it the share of the
// deals the play wins, the endgames searched, the moves its pass has valued of
// all it values, and the gain for each tile the bag may be (one tile), or
// every play valued, best first, each with its deals (two or more: a play's
// draws, the best's too, come by draws_of)
struct EndgameAnswer {
    bag: usize,
    steps: u64,
    nodes: u64,
    exact: bool,
    play: Option<kibitzer::JsonPlay>,
    value: Option<f64>,
    spread: f64,
    depth: Option<i8>,
    line: Option<Vec<EndgamePly>>,
    win: Option<f64>,
    candidates: Option<Vec<EndgameCandidate>>,
    endgames: Option<u64>,
    moves: Option<[usize; 2]>,
    // with tiles in the bag, the depth of the pass under way, which moves
    // counts (127 for a pass to the end); null before the search began and
    // once it is done
    depth_in_progress: Option<Option<i8>>,
    // the part of the search it is, k of n (endgame_new's part)
    part: Option<[usize; 2]>,
    out_of_memory_in: Option<&'static str>,
    stopped: Option<&'static str>, // "time" or "memory": what stopped it short
}

// an EndgameAnswer as it is written, its candidates those given
#[derive(serde::Serialize)]
struct EndgameWritten<'a, C> {
    bag: usize,
    steps: u64,
    nodes: u64,
    exact: bool,
    play: &'a Option<kibitzer::JsonPlay>,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<f64>,
    spread: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<&'a [EndgamePly]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    win: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidates: Option<C>,
    #[serde(skip_serializing_if = "Option::is_none")]
    endgames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    moves: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_in_progress: Option<Option<i8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    part: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_of_memory_in: Option<&'static str>,
    stopped: Option<&'static str>,
}

impl EndgameAnswer {
    fn with<C>(&self, candidates: Option<C>) -> EndgameWritten<'_, C> {
        EndgameWritten {
            bag: self.bag,
            steps: self.steps,
            nodes: self.nodes,
            exact: self.exact,
            play: &self.play,
            value: self.value,
            spread: self.spread,
            depth: self.depth,
            line: self.line.as_deref(),
            win: self.win,
            candidates,
            endgames: self.endgames,
            moves: self.moves,
            depth_in_progress: self.depth_in_progress,
            part: self.part,
            out_of_memory_in: self.out_of_memory_in,
            stopped: self.stopped,
        }
    }
}

// a candidate's draws: its place, those to write, and how many it has in all
type DrawsAt = (usize, Vec<EndgameBagDraw>, usize);

// the candidates of an endgame with tiles in the bag at these places (listed),
// each made as it is written; the draws are written once
struct Listed<'a, K: PageKind> {
    endgame: &'a Endgame<K>,
    places: std::ops::Range<usize>,
    draws: std::cell::Cell<Option<DrawsAt>>,
}

impl<K: PageKind> serde::Serialize for Listed<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let listed = (self.endgame).listed(self.places.clone(), self.draws.take());
        serializer.collect_seq(listed)
    }
}

// what stopped a step's search short of the game's end, none if nothing did
fn stopped_by(exact: bool, out_of_memory: bool) -> Option<&'static str> {
    if exact {
        None
    } else if out_of_memory {
        Some("memory")
    } else {
        Some("time")
    }
}

// an endgame a caller steps and frees: its rules and its own word graph, of
// the lexicon's words its board can still take, as wolges's endgame command
// prunes its graph (each held here at one address, for the solver's table to
// be given back to, so the lexicon's name may be evicted while it lives), the
// position (the board, the side to move's rack, the tiles it cannot see with
// each one's count, how many are in the bag, the player to move, its lead in
// millipoints, and the passes and scoreless turns before it), the memory cap,
// the solver's table between steps, with tiles in the bag the search so far
// (one tile's, or two or more's), and the last answer
struct Endgame<K: PageKind> {
    start: Vec<EndgameStart<K>>, // none or one: what its first steps have to make
    shortlist: Option<Shared<K>>,
    priority: Option<std::sync::Arc<[movegen::Play]>>,
    game_config: std::sync::Arc<CachedRules<K>>,
    kwg: std::sync::Arc<EndgameGraph>, // with its run letters, found as it was made
    lexicon: String,                   // the lexicon its graph was pruned from
    rules: String,                     // and the rules it was asked of
    board_tiles: Vec<u8>,
    rack: Vec<u8>,
    unseen: Vec<u8>,
    in_bag: bool,
    bag: usize,
    peg_bag: Option<endgame::PegBagProgress<true>>,
    root_moves: Option<endgame::RootMoves>,
    root_plays: Vec<movegen::Play>, // an empty bag's root moves, made at its first change
    steered: Vec<(movegen::Play, u8)>, // those not running
    running: Option<Option<endgame::RootMoves>>, // the rest, once one is not: none if none
    keep_first_moves: bool,
    turn: u8,
    lead: i32,
    scores: [i32; 2], // each player's, in points, as endgame_new took them
    pass_turns: u16,
    zero_turns: u16,
    max_memory: Option<usize>,
    page: fn() -> usize, // the page's memory, which the cap is at least
    reserve: usize,      // the table's bytes a first step reserves, 0 for none
    table: Option<endgame::KeptTable>,
    // the solver earlier steps kept, taken apart from what it borrows
    solver: Option<endgame::KeptSolver<kwg::Node24, K::Moves, true>>,
    finished: Option<(i8, equity::Equity)>, // an empty bag's deepest pass done, its value
    nodes: u64,                             // the nodes an empty bag's steps searched
    answer: EndgameAnswer,
    orders: Vec<endgame::PegOrderResults>, // walked since the last step
}

impl EndgameAnswer {
    // whether an empty bag's answer gives way to a later step's: the step's is
    // exact, or deeper, or at its depth worth more (a play the step proved
    // better); a step deepens on from the depth the steps before it finished,
    // and one stopped in its first pass answers from that depth
    fn gives_way_to(&self, step: &EndgameAnswer) -> bool {
        self.play.is_none()
            || step.exact
            || step.depth > self.depth
            || (step.depth == self.depth && step.value > self.value)
    }

    // a later step's answer taken when this one gives way to it, always with a
    // tile in the bag (its search resumes, so its answer only deepens); the
    // depth never falls, as an exact answer may come from a shallower search
    // than one before it, the table holding what that one finished. Otherwise
    // only its counts of steps and nodes are taken
    fn take(&mut self, step: EndgameAnswer, in_bag: bool) {
        if in_bag || self.gives_way_to(&step) {
            let depth = step.depth.max(self.depth);
            *self = EndgameAnswer { depth, ..step };
        } else {
            self.steps = step.steps;
            self.nodes = step.nodes;
        }
    }
}

// the endgames made, by handle; a handle is never used twice
type Endgames<K> = Made<Endgame<K>>;

fn no_endgame(handle: u32) -> String {
    format!("endgame {handle}: none such, or freed")
}

fn points(equity: equity::Equity) -> f64 {
    equity.raw() as f64 / equity::SCALE as f64
}

// an endgame's graph: the one pruned for it, with its run letters, or, where a
// cap had not room for the prune, its lexicon's own, held as the lexicon is
// and with none, which gives the same answers, only slower
enum EndgameGraph {
    Pruned(kwg::RunGraph<kwg::Node24>),
    Lexicon(std::sync::Arc<CachedKwg>, kwg::RunBits),
}

impl EndgameGraph {
    fn of_lexicon(lexicon: std::sync::Arc<CachedKwg>) -> Self {
        let none = kwg::RunBits::none_of(&lexicon.kwg);
        Self::Lexicon(lexicon, none)
    }

    fn kwg(&self) -> &std::sync::Arc<Kwg> {
        match self {
            Self::Pruned(graph) => graph.kwg(),
            Self::Lexicon(lexicon, _) => &lexicon.kwg,
        }
    }

    fn run_letters(&self) -> Result<kwg::RunLetters<'_>, String> {
        match self {
            Self::Pruned(graph) => Ok(graph.run_letters()),
            Self::Lexicon(lexicon, none) => none.of(&lexicon.kwg).map_err(wolges_err),
        }
    }
}

type StepSolver<'a, K> =
    endgame::EndgameSolver<'a, kwg::Node24, kwg::Node24, true, <K as GameKind>::Moves>;

// a step's solver: the one earlier steps kept, else one made within the step's
// cap, none where it has no room
macro_rules! step_solver {
    ($endgame: expr, $vocab: expr, $memory: expr) => {
        step_solver!($endgame, $endgame.game_config, $vocab, $memory)
    };
    ($endgame: expr, $rules: expr, $vocab: expr, $memory: expr) => {
        match $endgame.solver.take() {
            Some(kept) => endgame::EndgameSolver::with_kept(
                &$rules,
                $vocab,
                $endgame.kwg.run_letters()?,
                kept,
            )
            .map(Some),
            None => {
                match $rules.own_generator_within($memory)? {
                    Some(movegen) => endgame::EndgameSolver::<
                        kwg::Node24,
                        kwg::Node24,
                        true,
                        K::Moves,
                    >::with_generator_within(
                        &$rules,
                        $vocab,
                        $endgame.kwg.run_letters()?,
                        movegen,
                        (&$rules.no_leaves, $memory),
                    ),
                    None => Ok(None),
                }
            }
        }
        .map_err(wolges_err)?
    };
}

// the time of a request's ms, none past what a clock holds: no limit
fn time_of(ms: f64) -> Option<std::time::Duration> {
    std::time::Duration::try_from_secs_f64(ms / 1000.0).ok()
}

// what an endgame's first steps make before any search: its graph pruned for
// the board, and then the table of the endgame that warms it, given over to
// that graph
struct EndgameStart<K: PageKind> {
    job: PruneJob<K>,
    warm: Option<endgame::KeptTable>,
}

impl<K: PageKind> Endgame<K> {
    // goes on with what the first steps make: whether all is made, or it was
    // told to pause. Under a cap, pruned within it, and where it has not room
    // for the prune the lexicon's own graph stays, whatever the prune took let
    // go (the prune is for speed alone)
    fn start_on(&mut self, pause: Option<infer::Pause<'_>>) -> Result<bool, String> {
        let Some(start) = self.start.last_mut() else {
            return Ok(true);
        };
        let built = match start.job.prune_on(pause)? {
            prune::Pruned::Paused => return Ok(false),
            prune::Pruned::Refused => false,
            prune::Pruned::Built => true,
        };
        let Some(EndgameStart { job, warm }) = self.start.pop() else {
            return Ok(true);
        };
        let memory = job.memory.clone();
        let graph = built.then_some(job).map(PruneJob::graph);
        if let Some(graph) = graph.transpose()?.flatten() {
            let graph = kwg::RunGraph::new_if(graph, |bytes| {
                (memory.as_ref()).is_none_or(|memory| memory.has_room(bytes))
            });
            self.kwg = std::sync::Arc::new(EndgameGraph::Pruned(graph));
        }
        self.table =
            warm.map(|table| table.for_another_graph(&movegen::Vocab::bare(self.kwg.kwg())));
        Ok(true)
    }

    // start_on in at most time on the clock (none: no limit): the time left,
    // or none where the time ran out first
    fn started_within(
        &mut self,
        time: Option<std::time::Duration>,
        clock: endgame::Clock,
    ) -> Result<Option<Option<std::time::Duration>>, String> {
        if self.start.is_empty() {
            return Ok(Some(time));
        }
        let from = clock();
        let left = || time.map(|time| time.saturating_sub(clock().saturating_sub(from)));
        let late = || left().is_some_and(|left| left.is_zero());
        let done = self.start_on(time.is_some().then_some(&late))?;
        Ok(done.then(left))
    }

    // the step's cap, held as memory counts it (none: no cap)
    fn cap(&self, memory: fn() -> usize) -> Option<endgame::MemoryLimit> {
        (self.max_memory).map(|bytes| endgame::MemoryLimit {
            bytes: cap_bytes(bytes, (self.page)()),
            held: memory,
            reserved: Some(&RESERVED),
        })
    }

    // the table's bytes a first step reserves: under a cap, no more than half
    // the room it leaves, as a growing table holds its old buckets beside the
    // new ones, so the reserving never passes it
    fn reserve_in(&self, memory: fn() -> usize) -> usize {
        self.max_memory.map_or(self.reserve, |bytes| {
            self.reserve
                .min(cap_bytes(bytes, (self.page)()).saturating_sub(memory()) / 2)
        })
    }

    // a valued move's rows, of the splits from..to, valued again on the table
    // earlier steps kept as the steps valued them, under the memory cap; or
    // why some are missing
    fn draws(
        &mut self,
        play: &movegen::Play,
        rows: std::ops::Range<usize>,
        clock: endgame::Clock,
        memory: fn() -> usize,
    ) -> Result<Result<endgame::PegBagRows, endgame::PegBagRowsMissing>, String> {
        let cap = self.cap(memory);
        let Some(progress) = self.peg_bag.as_mut() else {
            return Err("draws_of: only with tiles in the bag".into());
        };
        let vocab = movegen::Vocab::bare(self.kwg.kwg());
        let Some(mut solver) = step_solver!(self, &vocab, cap.clone()) else {
            return Ok(Err(endgame::PegBagRowsMissing::Stopped {
                out_of_memory: true,
            }));
        };
        if let Some(table) = self.table.take()
            && solver.give_table(table).is_err()
        {
            return Err("endgame: its table belongs to other tables".into());
        }
        // shaped as a step's limits, which always have a time, but with no end
        let limits = endgame::Limits {
            time: Some(std::time::Duration::MAX),
            states: None,
            memory: cap,
            clock: Some(clock),
            stop: None,
        };
        let found = solver.peg_bag_rows(progress, play, rows, &limits);
        self.table = Some(solver.take_table());
        self.solver = Some(solver.into_kept());
        found.map_err(wolges_err)
    }

    // with tiles in the bag, a play's line to the game's end for one order of
    // the bag (EndgameSolver::peg_line), on the table earlier steps kept,
    // under the memory cap and in at most ms on the clock (none: no limit);
    // none where a limit stopped it, with whether the cap did, the line asked
    // again going on where it stopped
    fn line(
        &mut self,
        play: &movegen::Play,
        order: &[u8],
        (ms, clock): (Option<f64>, endgame::Clock),
        memory: fn() -> usize,
    ) -> Result<(Option<endgame::PegLine>, bool), String> {
        let time = ms.and_then(time_of);
        let Some(time) = self.started_within(time, clock)? else {
            return Ok((None, false));
        };
        let cap = self.cap(memory);
        let Some(progress) = self.peg_bag.as_mut() else {
            return Err("endgame_line: only with tiles in the bag".into());
        };
        let vocab = movegen::Vocab::bare(self.kwg.kwg());
        let Some(mut solver) = step_solver!(self, &vocab, cap.clone()) else {
            return Ok((None, true));
        };
        if let Some(table) = self.table.take()
            && solver.give_table(table).is_err()
        {
            return Err("endgame: its table belongs to other tables".into());
        }
        let limits = endgame::Limits {
            time,
            states: None,
            memory: cap,
            clock: Some(clock),
            stop: None,
        };
        let found = solver.peg_line(progress, play, order, &limits);
        self.table = Some(solver.take_table());
        self.solver = Some(solver.into_kept());
        match found.map_err(wolges_err)? {
            Ok(line) => Ok((Some(line), false)),
            Err(stop) => Ok((None, matches!(stop, endgame::Stop::Memory))),
        }
    }

    // with tiles in the bag, a play's results over the grouped bag orders of
    // its class at (EndgameSolver::peg_orders), walked on from those walked
    // before since the last step, on the table earlier steps kept, under the
    // memory cap: where they are kept (none where the cap refused the walk
    // room), and, where a limit stopped the walk, whether the cap did
    fn bag_orders(
        &mut self,
        play: &movegen::Play,
        at: std::ops::Range<usize>,
        clock: endgame::Clock,
        memory: fn() -> usize,
        time: Option<std::time::Duration>,
    ) -> Result<(Option<usize>, Option<bool>), String> {
        let cap = self.cap(memory);
        let Some(progress) = self.peg_bag.as_mut() else {
            return Err("endgame_bag_orders: only with tiles in the bag".into());
        };
        let vocab = movegen::Vocab::bare(self.kwg.kwg());
        let Some(mut solver) = step_solver!(self, &vocab, cap.clone()) else {
            return Ok((None, Some(true)));
        };
        if let Some(table) = self.table.take()
            && solver.give_table(table).is_err()
        {
            return Err("endgame: its table belongs to other tables".into());
        }
        let limits = endgame::Limits {
            time,
            states: None,
            memory: cap,
            clock: Some(clock),
            stop: None,
        };
        let kept = (self.orders.iter()).position(|kept| kept.play.as_ref() == Some(play));
        let kept = kept.unwrap_or_else(|| {
            self.orders.push(endgame::PegOrderResults::NONE);
            self.orders.len() - 1
        });
        let found = solver.peg_orders(progress, play, at, &limits, &mut self.orders[kept]);
        self.table = Some(solver.take_table());
        self.solver = Some(solver.into_kept());
        match found.map_err(wolges_err)? {
            Ok(_) => Ok((Some(kept), None)),
            Err(stop) => Ok((Some(kept), Some(matches!(stop, endgame::Stop::Memory)))),
        }
    }

    // the play at a place in the answer's candidates (listed's order): the
    // moves valued, best first, then the rest
    fn candidate(&self, index: usize) -> Option<movegen::Play> {
        let progress = self.peg_bag.as_ref()?;
        let valued = progress.answer_total();
        if index < valued {
            let found = progress.answer_moves(index..index + 1);
            return found.first().map(|valued| valued.play.clone());
        }
        progress.answer_unvalued().nth(index - valued).cloned()
    }

    // with tiles in the bag, the answer's candidates at the places given, best
    // first, from the search; with two or more, the one at the place draws
    // names takes those draws, of so many rows
    fn listed(
        &self,
        places: std::ops::Range<usize>,
        mut draws: Option<DrawsAt>,
    ) -> impl Iterator<Item = EndgameCandidate> + '_ {
        (self.peg_bag.iter())
            .flat_map(move |progress| self.listed_of(progress, places.clone(), draws.take()))
    }

    fn listed_of<'a>(
        &self,
        progress: &'a endgame::PegBagProgress<true>,
        places: std::ops::Range<usize>,
        mut draws: Option<DrawsAt>,
    ) -> impl Iterator<Item = EndgameCandidate> + use<'a, K> {
        let lead = points(equity::Equity::new(self.lead));
        let (_, deals) = progress.splits();
        let deals_f64 = deals.as_f64();
        let bag_orders = progress.bag_orders();
        let bag_orders_f64 = bag_orders.as_f64();
        let replies = progress.walks_both_replies();
        let from = places.start;
        // the moves valued, best first, then those not yet valued, each with
        // its win, value, and wins null
        let valued_total = progress.answer_total();
        // their places in the range, counted from the first of them
        let unvalued =
            places.start.saturating_sub(valued_total)..places.end.saturating_sub(valued_total);
        // each valued move's bag orders won a whole or half count, rounded so
        // from the share's sum
        let all = (deals.clone(), bag_orders.clone());
        let valued = (progress.answer_moves_in(places)).map(move |valued| EndgameCandidate {
            play: kibitzer::JsonPlay::of::<ScorerOf<K>>(&valued.play),
            win: Some(valued.win_pct),
            value: (valued.expected_margin).map(|margin| points(margin) - lead),
            draws: None,
            deals: Some(deals.clone()),
            won: Some(Some(valued.win_pct * deals_f64)),
            bag_orders: Some(bag_orders.clone()),
            bag_orders_won: Some(Some((valued.win_pct * bag_orders_f64 * 2.0).round() / 2.0)),
            bag_orders_won_adversarial: replies.then_some(
                (valued.adversarial_won_halves.as_ref()).map(|halves| halves.as_f64() / 2.0),
            ),
            bag_orders_won_cooperative: replies.then_some(
                (valued.cooperative_won_halves.as_ref()).map(|halves| halves.as_f64() / 2.0),
            ),
            bag_orders_won_adversarial_halves: replies.then_some(valued.adversarial_won_halves),
            bag_orders_won_cooperative_halves: replies.then_some(valued.cooperative_won_halves),
            draws_total: None,
            exact: valued.exact,
            cut: valued.cut,
        });
        let (deals, bag_orders) = all;
        let unvalued = (progress.answer_unvalued())
            .skip(unvalued.start)
            .take(unvalued.len());
        let unvalued = unvalued.map(move |play| EndgameCandidate {
            play: kibitzer::JsonPlay::of::<ScorerOf<K>>(play),
            win: None,
            value: None,
            draws: None,
            deals: Some(deals.clone()),
            won: Some(None),
            bag_orders: Some(bag_orders.clone()),
            bag_orders_won: Some(None),
            bag_orders_won_adversarial: replies.then_some(None),
            bag_orders_won_cooperative: replies.then_some(None),
            bag_orders_won_adversarial_halves: replies.then_some(None),
            bag_orders_won_cooperative_halves: replies.then_some(None),
            draws_total: None,
            exact: false,
            cut: false,
        });
        (from..)
            .zip(valued.chain(unvalued))
            .map(move |(at, mut candidate)| {
                if let Some((_, draws, rows)) = draws.take_if(|(place, ..)| *place == at) {
                    candidate.draws = Some(draws);
                    candidate.draws_total = Some(rows);
                }
                candidate
            })
    }

    // the answer as JSON, its candidates listed from the search with tiles in
    // the bag (listed)
    fn answer_json(&self, draws: Option<DrawsAt>) -> Result<String, String> {
        if self.peg_bag.is_none() {
            return try_json(&self.answer.with(self.answer.candidates.as_deref()));
        }
        try_json(&self.answer.with(Some(Listed {
            endgame: self,
            places: 0..usize::MAX,
            draws: draws.into(),
        })))
    }

    // the answer as JSON with only its candidates in the range, and how many
    // there are in all (as answer_json lists them); the one with the draws
    // given comes as drawn when it is not in the range
    fn answer_page(&self, range: [usize; 2], draws: Option<DrawsAt>) -> Result<String, String> {
        let Some(progress) = &self.peg_bag else {
            return page_json(&self.answer, range);
        };
        let total = progress.answer_total() + progress.answer_unvalued().count();
        let [from, to] = range.map(|at| at.min(total));
        let places = from..to.max(from);
        let (inside, outside) = match draws {
            Some(draws) if places.contains(&draws.0) => (Some(draws), None),
            draws => (None, draws),
        };
        let drawn = outside.and_then(|draws| {
            let index = draws.0;
            let candidate = self
                .listed(index..index.saturating_add(1), Some(draws))
                .next()?;
            Some(EndgameDrawn { index, candidate })
        });
        try_json(&EndgamePage {
            answer: self.answer.with(Some(Listed {
                endgame: self,
                places,
                draws: inside.into(),
            })),
            candidates_total: Some(total),
            drawn,
        })
    }

    // the candidate draws_of names, read as far as the step's solve cannot
    // change it, its play taken from the shortlist or decoded
    fn draws_named(&self, draws_of: DrawsOf) -> Result<DrawsNamed, String> {
        Ok(match draws_of {
            DrawsOf::Index(i) => DrawsNamed::Index(i),
            DrawsOf::Id { id } => {
                let shared = attached(&self.shortlist)?;
                let shortlist = shared.lock().map_err(err_to_str)?;
                DrawsNamed::Id(id, shortlist.play(id)?.clone())
            }
            DrawsOf::Play(play) => {
                let decoded = decode_json_play::<K>(&play).map_err(|e| format!("draws_of: {e}"))?;
                DrawsNamed::Play(serde_json::to_string(&play).map_err(err_to_str)?, decoded)
            }
        })
    }

    // the place in the answer's candidates of the one draws_of names
    fn place_of(&self, named: DrawsNamed) -> Result<usize, String> {
        match named {
            DrawsNamed::Index(i) => Ok(i),
            DrawsNamed::Id(id, play) => self
                .draws_place(&play)
                .0
                .ok_or_else(|| format!("draws_of: shortlist move {id} has no draws")),
            DrawsNamed::Play(json, play) => {
                let (at, total) = self.draws_place(&play);
                at.ok_or_else(|| {
                    format!("draws_of: {json} is no candidate of the {total} with draws")
                })
            }
        }
    }

    fn draws_place(&self, play: &movegen::Play) -> (Option<usize>, usize) {
        if let Some(progress) = self.peg_bag.as_ref() {
            return (progress.answer_place(play), progress.answer_total());
        }
        (None, 0)
    }

    // the side to move's rack and the other's, by player
    fn racks(&self) -> [Vec<u8>; 2] {
        let mut racks = [Vec::new(), Vec::new()];
        racks[self.turn as usize].extend_from_slice(&self.rack);
        racks[1 - self.turn as usize].extend(
            (0u8..)
                .zip(&self.unseen)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        racks
    }

    // with an empty bag, a root move's change, as a sim's candidate's: what it
    // was before (absent for a play that is no root move)
    fn change_root(
        &mut self,
        play: &movegen::Play,
        change: &SimChange,
        memory: fn() -> usize,
    ) -> Result<u8, String> {
        if self.root_plays.is_empty() {
            let cap = self.cap(memory);
            let vocab = movegen::Vocab::bare(self.kwg.kwg());
            let Some(mut solver) = step_solver!(self, &vocab, cap.clone()) else {
                return Err(OUT_OF_MEMORY.into());
            };
            let racks = self.racks();
            solver.init_after_scoreless_turns(
                &self.board_tiles,
                [&racks[0], &racks[1]],
                self.pass_turns,
                self.zero_turns,
            );
            let plays = solver.root_plays(self.turn, &mut self.root_moves);
            // one on the lexicon's own graph goes once another is made
            self.solver = self.start.is_empty().then(|| solver.into_kept());
            self.root_plays = plays.map_err(wolges_err)?.ok_or(OUT_OF_MEMORY)?;
        }
        if !self.root_plays.contains(play) {
            return Ok(STANDING_ABSENT);
        }
        let listed = self.steered.iter().position(|(other, _)| other == play);
        let was = listed.map_or(STANDING_RUNNING, |k| self.steered[k].1);
        let now = match change {
            SimChange::Add if was == STANDING_ABSENT => STANDING_RUNNING,
            SimChange::Resume if was == STANDING_PAUSED => STANDING_RUNNING,
            SimChange::Remove => STANDING_ABSENT,
            SimChange::Pause if was == STANDING_RUNNING => STANDING_PAUSED,
            _ => was,
        };
        match listed {
            _ if now == was => return Ok(was),
            Some(k) if now == STANDING_RUNNING => {
                self.steered.remove(k);
            }
            Some(k) => self.steered[k].1 = now,
            None => self.steered.push((play.clone(), now)),
        }
        let running = (self.root_plays.iter())
            .filter(|play| self.steered.iter().all(|(other, _)| other != *play))
            .cloned()
            .collect::<Vec<_>>();
        self.running = if self.steered.is_empty() {
            None
        } else if running.is_empty() {
            Some(None)
        } else {
            let mut state = game_state::GameState::new(&self.game_config);
            state.board_tiles.copy_from_slice(&self.board_tiles);
            state.turn = self.turn;
            state.players[self.turn as usize]
                .rack
                .clone_from(&self.rack);
            state.bag.set_from_iter([]);
            let mut taken = Taken::<PlayScoreRoom<K>>::from(&self.game_config.play_score_rooms)?;
            Some(Some(
                endgame::RootMoves::checked(
                    &movegen::BoardSnapshot::new(
                        &state.board_tiles,
                        &self.game_config,
                        &movegen::Vocab::bare(self.kwg.kwg()),
                        &self.game_config.no_leaves,
                    ),
                    &state,
                    running,
                    &mut taken.ps,
                )
                .map_err(wolges_err)?,
            ))
        };
        // the answer is searched afresh among the running moves
        self.finished = None;
        let a = &mut self.answer;
        (a.play, a.value, a.exact, a.depth) = (None, None, false, Some(0));
        a.spread = points(equity::Equity::new(self.lead));
        a.line = Some(Vec::new());
        self.order_paused();
        Ok(was)
    }

    // with an empty bag, the paused moves' first-move rows taken from the
    // answer, which they stay in as they were
    fn paused_rows(&mut self) -> Option<Vec<EndgameCandidate>> {
        let old = self.answer.candidates.take()?;
        let paused = (self.steered.iter())
            .filter(|&&(_, standing)| standing == STANDING_PAUSED)
            .map(|(play, _)| kibitzer::JsonPlay::of::<ScorerOf<K>>(play))
            .collect::<Vec<_>>();
        Some(
            old.into_iter()
                .filter(|row| paused.contains(&row.play))
                .collect(),
        )
    }

    // with an empty bag, the first moves listed without the removed ones, the
    // paused ones last
    fn order_paused(&mut self) {
        if self.steered.is_empty() {
            return;
        }
        let Some(listed) = self.answer.candidates.as_mut() else {
            return;
        };
        let standing = |row: &EndgameCandidate| {
            (self.steered.iter())
                .find(|(play, _)| kibitzer::JsonPlay::of::<ScorerOf<K>>(play) == row.play)
                .map(|&(_, standing)| standing)
        };
        listed.retain(|row| standing(row) != Some(STANDING_ABSENT));
        listed.sort_by_key(|row| standing(row).is_some());
    }

    // one solve of at most ms on the clock (none: no limit), on the table
    // earlier steps kept
    fn solve(
        &mut self,
        ms: Option<f64>,
        clock: endgame::Clock,
        memory: fn() -> usize,
        priority: &[movegen::Play],
    ) -> Result<(), String> {
        // the bag orders walked go with the search they were walked on
        self.orders.clear();
        if matches!(self.running, Some(None)) {
            return Ok(());
        }
        let time = ms.and_then(time_of);
        let Some(time) = self.started_within(time, clock)? else {
            self.answer.steps += 1;
            self.answer.stopped = Some("time");
            return Ok(());
        };
        let cap = self.cap(memory);
        let game_config = std::sync::Arc::clone(&self.game_config);
        let vocab = movegen::Vocab::bare(self.kwg.kwg());
        let Some(mut solver) = step_solver!(self, game_config, &vocab, cap.clone()) else {
            self.answer.stopped = Some("memory");
            return Ok(());
        };
        match self.table.take() {
            Some(table) => {
                if solver.give_table(table).is_err() {
                    return Err("endgame: its table belongs to other tables".into());
                }
            }
            None if self.reserve != 0 => {
                solver.reserve_table(self.reserve_in(memory));
            }
            None => {}
        }
        let limits = endgame::Limits {
            time,
            states: None,
            memory: cap,
            clock: Some(clock),
            stop: None,
        };
        // kept apart for a page's first call
        let search = match self.peg_bag {
            Some(_) => Self::searched_with_bag as fn(_, _, _, _) -> _,
            None => Self::searched_alone as _,
        };
        let answer = search(&mut *self, &mut solver, &limits, priority);
        self.table = Some(solver.take_table());
        self.solver = Some(solver.into_kept());
        let answer = answer?;
        let candidates = if self.keep_first_moves {
            Some(self.answer.candidates.take())
        } else if !self.in_bag && !self.steered.is_empty() {
            Some(self.paused_rows())
        } else {
            None
        };
        self.answer.take(answer, self.in_bag);
        if let Some(candidates) = candidates {
            self.answer.candidates = candidates;
        }
        Ok(())
    }

    // solve's answer with tiles in the bag
    fn searched_with_bag(
        &mut self,
        solver: &mut StepSolver<'_, K>,
        limits: &endgame::Limits,
        priority: &[movegen::Play],
    ) -> Result<EndgameAnswer, String> {
        let Some(progress) = self.peg_bag.as_mut() else {
            return Err("endgame: no tiles in the bag".into());
        };
        let peg = (solver.resume_peg_best(progress, limits, 1, priority))
            .map_err(wolges_err)?
            .map_err(|unsupported| unsupported.to_string())?;
        // the search's margins are the leads the game ends with; none yet when
        // a limit stopped it before it valued a move, as before a step
        let lead = points(equity::Equity::new(self.lead));
        let valued = peg.best_move.is_some();
        let value = valued.then(|| points(peg.expected_margin) - lead);
        let (endgames, nodes) = progress.searched();
        let (k, n) = progress.part_of();
        Ok(EndgameAnswer {
            stopped: stopped_by(peg.exact, peg.out_of_memory),
            part: (n > 1).then_some([k, n]),
            out_of_memory_in: None,
            bag: self.bag,
            steps: self.answer.steps + 1,
            nodes,
            exact: peg.exact,
            play: peg.best_move.as_ref().map(Into::into),
            value,
            spread: lead + value.unwrap_or(0.0),
            depth: Some(peg.depth),
            line: None,
            win: valued.then_some(peg.win_pct),
            // listed from the search as a read asks (listed)
            candidates: Some(Vec::new()),
            endgames: Some(endgames),
            moves: progress.moves().map(|(valued, of)| [valued, of]),
            depth_in_progress: Some(progress.depth_under_way()),
        })
    }

    // solve's answer with an empty bag
    fn searched_alone(
        &mut self,
        solver: &mut StepSolver<'_, K>,
        limits: &endgame::Limits,
        _: &[movegen::Play],
    ) -> Result<EndgameAnswer, String> {
        let mut racks = [Vec::new(), Vec::new()];
        racks[self.turn as usize].extend_from_slice(&self.rack);
        racks[1 - self.turn as usize].extend(
            (0u8..)
                .zip(&self.unseen)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        solver.init_after_scoreless_turns(
            &self.board_tiles,
            [&racks[0], &racks[1]],
            self.pass_turns,
            self.zero_turns,
        );
        let root_moves = match &mut self.running {
            Some(running) => running,
            None => &mut self.root_moves,
        };
        let solved = (solver.solve_a_step(self.turn, limits, self.finished, root_moves))
            .map_err(wolges_err)?;
        self.nodes += solver.searched();
        if let Some(value) = solved.value {
            self.finished = Some((solved.depth, value));
        }
        let mut line = Vec::new();
        solver
            .collect_pv(self.turn, &mut line, root_moves)
            .map_err(wolges_err)?;
        let lead = points(equity::Equity::new(self.lead));
        let value = solved.value.map(points);
        Ok(EndgameAnswer {
            stopped: match solver.line_cut() {
                true => Some("memory"),
                false => stopped_by(solved.exact, solved.out_of_memory),
            },
            part: None,
            out_of_memory_in: solved.out_of_memory_in_moves.then_some("moves"),
            bag: 0,
            steps: self.answer.steps + 1,
            nodes: self.nodes,
            exact: solved.exact,
            play: line
                .first()
                .map(|(_, play)| kibitzer::JsonPlay::of::<ScorerOf<K>>(play)),
            value,
            spread: lead + value.unwrap_or(0.0),
            depth: Some(solved.depth),
            line: Some(
                (line.iter())
                    .map(|(value, play)| EndgamePly {
                        play: kibitzer::JsonPlay::of::<ScorerOf<K>>(play),
                        value: points(*value),
                    })
                    .collect(),
            ),
            win: None,
            candidates: None,
            endgames: None,
            moves: None,
            depth_in_progress: None,
        })
    }

    // with an empty bag, every first move's value, on the table the steps
    // kept, in at most ms milliseconds, into the answer's candidates: best
    // first, each exact once no line is cut short; one a limit stopped before
    // its first depth is left out
    fn value_first_moves(
        &mut self,
        ms: f64,
        clock: endgame::Clock,
        memory: fn() -> usize,
        priority: &[movegen::Play],
    ) -> Result<(), String> {
        if matches!(self.running, Some(None)) {
            return Ok(());
        }
        let Some(time) = self.started_within(time_of(ms), clock)? else {
            return Ok(());
        };
        let cap = self.cap(memory);
        let vocab = movegen::Vocab::bare(self.kwg.kwg());
        let Some(mut solver) = step_solver!(self, &vocab, cap.clone()) else {
            self.answer.stopped = Some("memory");
            return Ok(());
        };
        match self.table.take() {
            Some(table) => {
                if solver.give_table(table).is_err() {
                    return Err("endgame: its table belongs to other tables".into());
                }
            }
            None if self.reserve != 0 => {
                solver.reserve_table(self.reserve_in(memory));
            }
            None => {}
        }
        let limits = endgame::Limits {
            time,
            states: None,
            memory: cap,
            clock: Some(clock),
            stop: None,
        };
        let lead = points(equity::Equity::new(self.lead));
        let mut racks = [Vec::new(), Vec::new()];
        racks[self.turn as usize].extend_from_slice(&self.rack);
        racks[1 - self.turn as usize].extend(
            (0u8..)
                .zip(&self.unseen)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        solver.init_after_scoreless_turns(
            &self.board_tiles,
            [&racks[0], &racks[1]],
            self.pass_turns,
            self.zero_turns,
        );
        let root_moves = match &mut self.running {
            Some(running) => running,
            None => &mut self.root_moves,
        };
        let valued = solver.value_first_moves(self.turn, &limits, root_moves, priority);
        self.nodes += solver.searched();
        self.table = Some(solver.take_table());
        self.solver = Some(solver.into_kept());
        let valued = valued.map_err(wolges_err)?;
        let candidates = (valued.iter())
            .filter_map(|first| {
                let value = points(first.value?);
                let spread = lead + value;
                Some(EndgameCandidate {
                    play: kibitzer::JsonPlay::of::<ScorerOf<K>>(&first.play),
                    win: Some(if spread > 0.0 {
                        1.0
                    } else if spread < 0.0 {
                        0.0
                    } else {
                        0.5
                    }),
                    value: Some(value),
                    draws: None,
                    deals: None,
                    won: None,
                    bag_orders: None,
                    bag_orders_won: None,
                    bag_orders_won_adversarial: None,
                    bag_orders_won_cooperative: None,
                    bag_orders_won_adversarial_halves: None,
                    bag_orders_won_cooperative_halves: None,
                    draws_total: None,
                    exact: first.exact,
                    cut: false,
                })
            })
            .collect::<Vec<_>>();
        if self.keep_first_moves {
            let kept = self.answer.candidates.get_or_insert_default();
            // each kept move's place by its play's hash, made once a step
            let hasher = fash::MyHasherDefault::default();
            let mut place_of_hash = fash::MyHashMap::<u64, usize>::default();
            if kept.try_reserve(candidates.len()).is_err()
                || (place_of_hash.try_reserve(kept.len() + candidates.len())).is_err()
            {
                return Err(OUT_OF_MEMORY.into());
            }
            for (at, old) in kept.iter().enumerate() {
                place_of_hash
                    .entry(json_play_hash(&hasher, &old.play))
                    .or_insert(at);
            }
            for candidate in candidates {
                let hash = json_play_hash(&hasher, &candidate.play);
                let at = match place_of_hash.get(&hash) {
                    Some(&at) if kept[at].play == candidate.play => Some(at),
                    // another play has its hash: it is kept if it is found
                    Some(_) => kept.iter().position(|old| old.play == candidate.play),
                    None => None,
                };
                match at {
                    Some(at) if !kept[at].exact || candidate.exact => kept[at] = candidate,
                    None => {
                        place_of_hash.entry(hash).or_insert(kept.len());
                        kept.push(candidate);
                    }
                    _ => {}
                }
            }
            kept.sort_by(|a, b| match (b.value, a.value) {
                (Some(b), Some(a)) => b.total_cmp(&a),
                (b, a) => b.is_some().cmp(&a.is_some()),
            });
        } else {
            let mut candidates = candidates;
            candidates.extend(self.paused_rows().into_iter().flatten());
            self.answer.candidates = Some(candidates);
        }
        self.order_paused();
        Ok(())
    }
}

// a refusal of wolges's root move check, naming the field the plays came in
// (wolges names them root_moves)
fn root_moves_refusal(err: error::BoxAnyError, field: &str) -> String {
    let message = wolges_err(err);
    match message.strip_prefix("root_moves") {
        Some(rest) => format!("{field}{rest}"),
        None => message,
    }
}

// a play's hash by what its JSON holds, equal plays hashing alike
fn json_play_hash(hasher: &fash::MyHasherDefault, play: &kibitzer::JsonPlay) -> u64 {
    use std::hash::BuildHasher;
    match play {
        kibitzer::JsonPlay::Exchange { tiles } => hasher.hash_one((0u8, tiles)),
        kibitzer::JsonPlay::Play {
            down,
            lane,
            idx,
            word,
            score,
        } => hasher.hash_one((1u8, down, lane, idx, word, score)),
    }
}

impl<K: PageKind> Page<K> {
    // a new endgame's handle
    pub fn endgame_new(&self, req_str: &str) -> Result<u32, String> {
        let (memory, page) = (self.host.held, self.host.size);
        let mut req = serde_json::from_str::<EndgameNewRequest>(req_str).map_err(err_to_str)?;
        req.rules = rules_asked::<K>(req_str, req.rules)?;
        let kwg = self.kwg(&req.lexicon)?;
        let game_config = self.rules(&req.rules)?;
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        if game_config.num_players() != 2 {
            return Err("endgame: the rules are not for two players".into());
        }
        let rack_size = game_config.rack_size() as usize;
        if req.rack.is_empty() {
            return Err("endgame: the rack is empty".into());
        }
        if req.rack.len() > rack_size {
            return Err(format!(
                "rack: max {rack_size} tiles, found {} tiles",
                req.rack.len()
            ));
        }
        let turn = req.turn as usize;
        if turn >= 2 {
            return Err(format!("turn: must be >= 0 and < 2, found {turn}"));
        }
        if req.scores.len() != 2 {
            return Err(format!(
                "scores: length must be 2, found {}",
                req.scores.len()
            ));
        }
        // a request's scores are points; the game keeps millipoints
        let scores = (req.scores.iter())
            .map(|&points| points.checked_mul(equity::SCALE))
            .collect::<Option<Vec<_>>>()
            .and_then(|scores| scores[turn].checked_sub(scores[1 - turn]))
            .ok_or_else(|| {
                format!(
                    "scores: each must be within {} points, and their difference too, found [{}]",
                    i32::MAX / equity::SCALE,
                    error::Joined(&req.scores, ", ")
                )
            })?;
        // a cap past what the page can have is never reached
        // the cap in bytes, as many as a usize holds at most (on wasm32, 4096
        // MiB shifted would wrap to none)
        let max_memory = req.max_memory_mb.map(|mb| mb.saturating_mul(1 << 20));
        let limit = max_memory.map(|bytes| endgame::MemoryLimit {
            bytes: cap_bytes(bytes, page()),
            held: memory,
            reserved: Some(&RESERVED),
        });

        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare_of::<ScorerOf<K>>(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        let shortlist = self.attach_shortlist(
            req.shortlist,
            &req.rules,
            &kwg,
            &kibitzer.board_tiles,
            &req.rack,
        )?;
        if req.root_moves.is_some() && req.root_ids.is_some() {
            return Err("give root_moves or root_ids, not both".into());
        }
        // the tiles the side to move cannot see: the other side's rack, and
        // the bag's, if any
        let unseen = kibitzer.available_tally.clone();
        let num_unseen = unseen.iter().map(|&count| count as usize).sum::<usize>();
        // the other side holding no tiles went out, so the game is over
        if num_unseen == 0 {
            return Err("endgame: the other side holds no tiles, so the game is over".into());
        }
        let bag = num_unseen.saturating_sub(rack_size);
        let in_bag = bag != 0;
        if in_bag && req.rack.len() != rack_size && req.mover_unknown == 0 {
            return Err("endgame: with a tile in the bag the rack must be full".into());
        }
        // with two tiles or more in the bag, what each player knows and the
        // exchanges made are the position's too
        let committed_exchange = bag == 1 && game_config.exchange_tile_limit() <= 1;
        let bag_options = req.estimates || req.cuts.is_some() || req.part.is_some();
        let bag_search = if in_bag {
            let fields_required = bag >= 2 || committed_exchange || bag_options;
            let model = match req.model.as_deref() {
                Some("info_sets") => endgame::PegModel::InfoSets,
                Some("determinized") => endgame::PegModel::Determinized,
                Some("random_draws") => endgame::PegModel::RandomDraws,
                Some("adversarial") => endgame::PegModel::Adversarial,
                Some("cooperative") => endgame::PegModel::Cooperative,
                found => {
                    let quoted;
                    let found: &dyn std::fmt::Display = match found {
                        Some(found) => {
                            quoted = error::Quoted(found);
                            &quoted
                        }
                        None => &"none",
                    };
                    return Err(format!(
                        "model: \"info_sets\", \"determinized\", \"random_draws\", \"adversarial\", or \"cooperative\" with {bag} tiles in the bag, found {found}"
                    ));
                }
            };
            let exchanges = match req.exchanges {
                Some(made) => made,
                None if !fields_required => [0, 0],
                None => {
                    return Err(format!(
                        "exchanges: each player's, with {bag} tiles in the bag"
                    ));
                }
            };
            if exchanges.iter().any(|&made| made < 0) {
                return Err(format!(
                    "exchanges: each must be >= 0, found [{}]",
                    error::Joined(&exchanges, ", ")
                ));
            }
            // the opponent's rack is full with a tile in the bag
            check_known("known", &req.known, rack_size, &unseen)?;
            Some((model, exchanges))
        } else {
            None
        };
        let mut rack = req.rack;
        rack.sort_unstable();
        let root_field = if req.root_ids.is_some() {
            "root_ids"
        } else {
            "root_moves"
        };
        let root_plays = match (req.root_moves, req.root_ids) {
            (Some(requested), None) => Some(decode_root_plays::<K>(&requested, "root_moves")?),
            (None, Some(ids)) => Some(copy_plays(attached(&shortlist)?, &ids)?),
            (None, None) => None,
            (Some(_), Some(_)) => unreachable!("root lists already checked"),
        };
        let mut root_moves = if let Some(plays) = root_plays {
            let mut state = game_state::GameState::new(&game_config);
            state.board_tiles.copy_from_slice(&kibitzer.board_tiles);
            state.turn = req.turn;
            state.players[turn].rack.clone_from(&rack);
            state.players[turn].num_exchanges =
                bag_search.as_ref().map_or(0, |(_, made)| made[turn]);
            state.bag.set_from_iter(std::iter::repeat_n(0, bag));
            let mut taken = Taken::<PlayScoreRoom<K>>::from(&game_config.play_score_rooms)?;
            Some(
                endgame::RootMoves::checked(
                    &movegen::BoardSnapshot::new(
                        &state.board_tiles,
                        &game_config,
                        &movegen::Vocab::bare(&kwg.kwg),
                        &game_config.no_leaves,
                    ),
                    &state,
                    plays,
                    &mut taken.ps,
                )
                .map_err(|err| root_moves_refusal(err, root_field))?,
            )
        } else {
            None
        };
        let peg_bag = match bag_search {
            Some((model, exchanges)) => {
                // the position's splits, laid in the first steps, taken only
                // where the cap has room for them
                let progress = endgame::PegBagProgress::new_in_steps::<ScorerOf<K>>(
                    &game_config,
                    endgame::PegBagPosition {
                        mover: req.turn,
                        board: kibitzer.board_tiles.clone(),
                        mover_rack: rack.clone(),
                        unseen_tally: unseen.clone(),
                        bag_size: bag,
                        score_diff: equity::Equity::new(scores),
                        scoreless: [req.pass_turns, req.zero_turns],
                        exchanges,
                        model,
                        opponent_known: req.known,
                    },
                    endgame::PegBagChoices {
                        part: req.part.map_or((0, 1), |[k, n]| (k, n)),
                        estimates: req.estimates,
                        cuts: req.cuts != Some(false),
                        mover_unknown: req.mover_unknown,
                        roots: match root_moves.take() {
                            Some(root_moves) => endgame::PegBagRoots::Only(root_moves),
                            None => endgame::PegBagRoots::Every,
                        },
                    },
                    limit.as_ref(),
                )
                .map_err(wolges_err)?
                .ok_or(OUT_OF_MEMORY)?;
                Some(progress)
            }
            None => None,
        };
        // an endgame warmed by one before it (warm_from), of the same rules
        // and
        // lexicon: the new one takes that one's table, which then leaves that
        // one, whose later steps start cold, and is given over to a graph
        // pruned anew from the lexicon's own, never that one's: a phony left
        // on the board since lets a valid move make a word that one's prune
        // dropped. The bag may hold tiles in either, as a search with tiles in
        // the bag keeps what its endgames learn in the same table. Taken last,
        // so a request refused leaves the table where it was
        let warm = match req.warm_from {
            None => None,
            Some(from) => {
                let endgames = self.endgames.lock().map_err(err_to_str)?;
                let source = endgames
                    .live
                    .get(&from)
                    .ok_or_else(|| format!("warm_from: {}", no_endgame(from)))?;
                if source.rules != req.rules || source.lexicon != req.lexicon {
                    return Err(format!(
                        "warm_from: endgame {from} has other rules or another lexicon"
                    ));
                }
                // the source's own game_config too: a table goes only to a
                // solver of the very tables it was made with
                Some((from, std::sync::Arc::clone(&source.game_config)))
            }
        };
        let (game_config, warm) = match warm {
            Some((from, config)) => {
                let mut endgames = self.endgames.lock().map_err(err_to_str)?;
                let source = (endgames.live.get_mut(&from))
                    .ok_or_else(|| format!("warm_from: {}", no_endgame(from)))?;
                let table = source.table.take();
                let start = source.start.last_mut();
                (config, table.or_else(|| start?.warm.take()))
            }
            None => (std::sync::Arc::clone(&game_config), None),
        };
        // a graph pruned already is taken with its run letters, where they
        // fit; any other is pruned in the first steps
        let (graph, table, start) = if req.pruned || !K::TAKES_GRAPH {
            let bits = kwg
                .kwg
                .run_bits_if(|bytes| limit.as_ref().is_none_or(|memory| memory.has_room(bytes)));
            let graph = EndgameGraph::Lexicon(std::sync::Arc::clone(&kwg), bits);
            let vocab = movegen::Vocab::bare(&kwg.kwg);
            let table = warm.map(|table| table.for_another_graph(&vocab));
            (graph, table, Vec::new())
        } else {
            let job = PruneJob::new(
                (
                    std::sync::Arc::clone(&game_config),
                    std::sync::Arc::clone(&kwg),
                ),
                &kibitzer.board_tiles,
                limit.clone(),
                Vec::new(),
            )?;
            let mut start = Vec::new();
            if start.try_reserve_exact(1).is_err() {
                return Err(OUT_OF_MEMORY.into());
            }
            start.push(EndgameStart { job, warm });
            (EndgameGraph::of_lexicon(kwg), None, start)
        };
        let kwg = std::sync::Arc::new(graph);
        let reserve = (req.reserve_mb.unwrap_or(0).saturating_mul(1 << 20))
            .min(max_memory.map_or(usize::MAX, |bytes| cap_bytes(bytes, page()) / 2));
        let endgame = Endgame {
            start,
            shortlist,
            priority: None,
            game_config,
            kwg,
            lexicon: req.lexicon,
            rules: req.rules,
            board_tiles: kibitzer.board_tiles.clone(),
            rack,
            unseen,
            in_bag,
            bag,
            peg_bag,
            root_moves,
            root_plays: Vec::new(),
            steered: Vec::new(),
            running: None,
            keep_first_moves: false,
            turn: req.turn,
            lead: scores,
            scores: [req.scores[0], req.scores[1]],
            pass_turns: req.pass_turns,
            zero_turns: req.zero_turns,
            max_memory,
            page,
            reserve,
            table,
            solver: None,
            finished: None,
            nodes: 0,
            orders: Vec::new(),
            answer: EndgameAnswer {
                stopped: None,
                part: req.part.filter(|&[_, n]| n > 1),
                out_of_memory_in: None,
                bag,
                steps: 0,
                nodes: 0,
                exact: false,
                play: None,
                value: None,
                spread: points(equity::Equity::new(scores)),
                depth: Some(0),
                line: (!in_bag).then(Vec::new),
                win: None,
                candidates: in_bag.then(Vec::new),
                endgames: in_bag.then_some(0),
                moves: None,
                depth_in_progress: in_bag.then_some(None),
            },
        };

        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let handle = endgames
            .made
            .checked_add(1)
            .ok_or("too many endgames made")?;
        endgames.live.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        endgames.made = handle;
        endgames.live.insert(handle, endgame);
        Ok(handle)
    }

    // order pending first plays for subsequent steps. An empty array clears
    // it.
    pub fn endgame_prioritize(&self, handle: u32, ids: &[u32]) -> Result<(), String> {
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let endgame = endgames
            .live
            .get_mut(&handle)
            .ok_or_else(|| no_endgame(handle))?;
        if ids.is_empty() {
            endgame.priority = None;
        } else {
            let shortlist = attached(&endgame.shortlist)?;
            endgame.priority = Some(copy_plays(shortlist, ids)?.into());
            if endgame.bag == 0 {
                endgame.keep_first_moves = true;
            }
        }
        Ok(())
    }

    fn endgame_change_plays(
        &self,
        handle: u32,
        plays: &[movegen::Play],
        change: SimChange,
    ) -> Result<Vec<u8>, String> {
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let endgame = endgames
            .live
            .get_mut(&handle)
            .ok_or_else(|| no_endgame(handle))?;
        let peg_change = || match change {
            SimChange::Add => endgame::PegBagChange::Add,
            SimChange::Remove => endgame::PegBagChange::Remove,
            SimChange::Pause => endgame::PegBagChange::Pause,
            SimChange::Resume => endgame::PegBagChange::Resume,
        };
        let standing = |was| match was {
            endgame::PegBagStanding::Absent => STANDING_ABSENT,
            endgame::PegBagStanding::Running => STANDING_RUNNING,
            endgame::PegBagStanding::Paused => STANDING_PAUSED,
        };
        let mut before = Vec::new();
        before
            .try_reserve_exact(plays.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for play in plays {
            let was = if let Some(progress) = endgame.peg_bag.as_mut() {
                standing(progress.change(play, peg_change()))
            } else {
                endgame.change_root(play, &change, self.host.held)?
            };
            before.push(was);
        }
        if !plays.is_empty() {
            endgame.answer.exact = false;
        }
        Ok(before)
    }
}

#[derive(serde::Serialize)]
struct EndgameChanged {
    play: kibitzer::JsonPlay,
    was: &'static str,
}

impl<K: PageKind> Page<K> {
    pub fn endgame_change(
        &self,
        handle: u32,
        plays_str: &str,
        change: SimChange,
    ) -> Result<String, String> {
        let requested =
            serde_json::from_str::<Vec<kibitzer::JsonPlay>>(plays_str).map_err(err_to_str)?;
        let plays = decode_root_plays::<K>(&requested, "plays")?;
        let before = self.endgame_change_plays(handle, &plays, change)?;
        let answer = (plays.iter().zip(before))
            .map(|(play, was)| EndgameChanged {
                play: kibitzer::JsonPlay::of::<ScorerOf<K>>(play),
                was: ["absent", "running", "paused"][was as usize],
            })
            .collect::<Vec<_>>();
        serde_json::to_string(&answer).map_err(err_to_str)
    }

    pub fn endgame_change_ids(
        &self,
        handle: u32,
        ids: &[u32],
        change: SimChange,
    ) -> Result<Vec<u8>, String> {
        let plays = {
            let endgames = self.endgames.lock().map_err(err_to_str)?;
            let endgame = endgames
                .live
                .get(&handle)
                .ok_or_else(|| no_endgame(handle))?;
            copy_plays(attached(&endgame.shortlist)?, ids)?
        };
        self.endgame_change_plays(handle, &plays, change)
    }

    // a step of an endgame, as EndgameAnswer
    pub fn endgame_step(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let (clock, memory) = (self.host.clock, self.host.held);
        let req = serde_json::from_str::<EndgameStepRequest>(req_str).map_err(err_to_str)?;
        let ms = match req.ms {
            Some(ms) if ms >= 0.0 && ms.is_finite() => Some(ms),
            Some(ms) => return Err(format!("ms: {ms} is not a time to run")),
            None => None,
        };
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let endgame = endgames
            .live
            .get_mut(&handle)
            .ok_or_else(|| no_endgame(handle))?;
        if let Some(ms) = req.first_moves_ms {
            if !(ms >= 0.0 && ms.is_finite()) {
                return Err(format!("first_moves_ms: {ms} is not a time to run"));
            }
            if endgame.bag != 0 {
                return Err(
                    "first_moves_ms: with tiles in the bag every move is valued in candidates"
                        .into(),
                );
            }
        }
        // the answer asked for, checked before the step's solve, so that a
        // step refused for it changes nothing
        if req.draws_of.is_none() && req.draws_range.is_some() {
            return Err("draws_range: it pages draws_of's rows, so give draws_of".into());
        }
        if req.draws_of.is_none() && req.drawn_range.is_some() {
            return Err("drawn_range: it pages draws_of's drawn rows, so give draws_of".into());
        }
        let draws_of = (req.draws_of)
            .map(|draws_of| endgame.draws_named(draws_of))
            .transpose()?;
        let inline = (req.priority.as_ref())
            .map(|plays| decode_root_plays::<K>(plays, "priority"))
            .transpose()?;
        if inline.as_ref().is_some_and(|plays| !plays.is_empty()) && endgame.bag == 0 {
            endgame.keep_first_moves = true;
        }
        let kept = endgame.priority.clone();
        let priority = inline.as_deref().or(kept.as_deref()).unwrap_or(&[]);
        // an exact answer stays: no solve can better it
        if ms.is_none_or(|ms| ms > 0.0) && !endgame.answer.exact {
            endgame.solve(ms, clock, memory, priority)?;
        }
        if let Some(ms) = req.first_moves_ms {
            crate::apart(|| endgame.value_first_moves(ms, clock, memory, priority))?;
        }
        let no_draws = endgame.peg_bag.is_none();
        if req.brief && (draws_of.is_none() || no_draws) && req.candidates_range.is_none() {
            let a = &endgame.answer;
            let brief = EndgameBrief {
                bag: a.bag,
                steps: a.steps,
                nodes: a.nodes,
                exact: a.exact,
                play: &a.play,
                value: a.value,
                spread: a.spread,
                depth: a.depth,
                win: a.win,
                endgames: a.endgames,
                moves: a.moves,
                depth_in_progress: a.depth_in_progress,
                part: a.part,
                out_of_memory_in: a.out_of_memory_in,
                stopped: a.stopped,
            };
            return serde_json::to_string(&brief).map_err(err_to_str);
        }
        let Some(draws_of) = draws_of else {
            if let Some(range) = req.candidates_range {
                return endgame.answer_page(range, None);
            }
            return endgame.answer_json(None);
        };
        if no_draws {
            return match req.candidates_range {
                Some(range) => endgame.answer_page(range, None),
                None => endgame.answer_json(None),
            };
        }
        let i = endgame.place_of(draws_of)?;
        let listed = endgame.peg_bag.as_ref().map(|progress| {
            let total = progress.answer_total();
            (progress.answer_moves(i..i.saturating_add(1)).pop(), total)
        });
        let Some((Some(valued), _)) = listed else {
            return Err(format!(
                "draws_of: {i} is no candidate of the {} with draws",
                listed.map_or(0, |(_, total)| total)
            ));
        };
        let play = valued.play.clone();
        let lead = points(equity::Equity::new(endgame.lead));
        let total = endgame.peg_bag.as_ref().map_or(0, |p| p.splits().0);
        let [from, to] = req
            .draws_range
            .unwrap_or([0, total])
            .map(|at| at.min(total));
        let to = to.max(from);
        let draws = crate::apart(|| {
            let rows = endgame.draws(&play, from..to, clock, memory)?;
            Ok::<_, String>(rows.map(|rows| bag_draws(rows, lead, req.drawn_range)))
        })?;
        let draws = match draws {
            Ok(draws) => draws,
            Err(endgame::PegBagRowsMissing::Stopped {
                out_of_memory: true,
            }) => {
                // the cap stopped the rows: the answer as it is, saying so
                let a = &mut endgame.answer;
                let (was, was_in) = (a.stopped, a.out_of_memory_in);
                (a.stopped, a.out_of_memory_in) = (Some("memory"), Some("draws"));
                let answer = match req.candidates_range {
                    Some(range) => endgame.answer_page(range, None),
                    None => endgame.answer_json(None),
                };
                let a = &mut endgame.answer;
                (a.stopped, a.out_of_memory_in) = (was, was_in);
                return answer;
            }
            Err(missing) => return Err(format!("draws_of: no rows, {missing}")),
        };
        if let Some(range) = req.candidates_range {
            return endgame.answer_page(range, Some((i, draws, total)));
        }
        endgame.answer_json(Some((i, draws, total)))
    }
}

// endgame_line: a play and one order of the bag's tiles, as drawn, and at most
// this many milliseconds (none: no limit)
#[derive(serde::Deserialize)]
struct EndgameLineRequest {
    play: kibitzer::JsonPlay,
    order: Vec<u8>,
    #[serde(deserialize_with = "nullable")]
    ms: Option<f64>,
}

// a ply of endgame_line's line: the player that makes it and the play
#[derive(serde::Serialize)]
struct EndgameLinePly {
    player: u8,
    play: kibitzer::JsonPlay,
}

// endgame_line's line, each ply as EndgameLinePly, written from the line found
struct EndgameLineJson<'a, K>(&'a [(u8, movegen::Play)], PhantomData<K>);

impl<K: PageKind> serde::Serialize for EndgameLineJson<'_, K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|(player, play)| EndgameLinePly {
            player: *player,
            play: kibitzer::JsonPlay::of::<ScorerOf<K>>(play),
        }))
    }
}

// endgame_line's answer: the line, each player's score at the game's end, in
// points, and the mover's outcome ("win", "draw", or "loss"), each none where
// a limit stopped it; and what did, as EndgameAnswer's
#[derive(serde::Serialize)]
#[serde(bound = "")]
struct EndgameLineAnswer<'a, K: PageKind> {
    line: Option<EndgameLineJson<'a, K>>,
    scores: Option<[f64; 2]>,
    outcome: Option<&'static str>,
    stopped: Option<&'static str>,
}

impl<K: PageKind> Page<K> {
    // a play's line to the game's end for one order of the bag, as
    // EndgameLineAnswer
    pub fn endgame_line(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let (clock, memory) = (self.host.clock, self.host.held);
        let req = serde_json::from_str::<EndgameLineRequest>(req_str).map_err(err_to_str)?;
        let ms = match req.ms {
            Some(ms) if ms >= 0.0 && ms.is_finite() => Some(ms),
            Some(ms) => return Err(format!("ms: {ms} is not a time to run")),
            None => None,
        };
        let play = decode_json_play::<K>(&req.play).map_err(|e| format!("play: {e}"))?;
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let endgame = endgames
            .live
            .get_mut(&handle)
            .ok_or_else(|| no_endgame(handle))?;
        let (line, out_of_memory) = endgame.line(&play, &req.order, (ms, clock), memory)?;
        let scores = |line: &endgame::PegLine| {
            [0, 1].map(|player| f64::from(endgame.scores[player]) + points(line.gained[player]))
        };
        let answer = EndgameLineAnswer {
            line: line
                .as_ref()
                .map(|line| EndgameLineJson::<K>(&line.plays, PhantomData)),
            scores: line.as_ref().map(scores),
            outcome: line.as_ref().map(|line| match line.outcome {
                std::cmp::Ordering::Greater => "win",
                std::cmp::Ordering::Equal => "draw",
                std::cmp::Ordering::Less => "loss",
            }),
            stopped: stopped_by(line.is_some(), out_of_memory),
        };
        serde_json::to_string(&answer).map_err(err_to_str)
    }
}

// the tiles a play plays: a placement's on the board, an exchange's thrown
// back, none for a pass
fn tiles_played(play: &movegen::Play) -> usize {
    match play {
        movegen::Play::Place { word, .. } => word.iter().filter(|&&tile| tile != 0).count(),
        movegen::Play::Exchange { tiles } => tiles.len(),
    }
}

// endgame_bag_orders's request, read by hand: plays, by their places in the
// last answer's candidates; from, the first grouped bag order of the page; and
// count, how many of them (null: to the end). A field missing or of another
// type is refused as serde_json refuses one, at the request's end
fn bag_orders_request(req_str: &str) -> Result<BagOrdersAsked, String> {
    let req = serde_json::from_str::<serde_json::Value>(req_str).map_err(err_to_str)?;
    // where serde_json points: the request's last character
    let end = req_str.trim_end();
    let line = end.matches('\n').count() + 1;
    let column = end.len() - end.rfind('\n').map_or(0, |at| at + 1);
    let refused = |message: String| format!("{message} at line {line} column {column}");
    let field =
        |name: &str| (req.get(name)).ok_or_else(|| refused(format!("missing field `{name}`")));
    let read = |e: serde_json::Error| refused(e.to_string());
    let plays = serde_json::from_value::<Vec<usize>>(field("plays")?.clone()).map_err(read)?;
    let from = serde_json::from_value::<usize>(field("from")?.clone()).map_err(read)?;
    let count = serde_json::from_value::<Option<usize>>(field("count")?.clone()).map_err(read)?;
    let ms = match serde_json::from_value::<Option<f64>>(field("ms")?.clone()).map_err(read)? {
        Some(ms) if ms >= 0.0 && ms.is_finite() => Some(ms),
        Some(ms) => return Err(format!("ms: {ms} is not a time to run")),
        None => None,
    };
    Ok((plays, from, count, ms))
}

// an endgame_bag_orders request: the plays' places, the page's first order and
// how many, and the most milliseconds to walk (none: no limit)
type BagOrdersAsked = (Vec<usize>, usize, Option<usize>, Option<f64>);

impl<K: PageKind> Page<K> {
    // which bag orders each play asked wins: classes, one for each count of
    // tiles played among the plays asked (tiles, total, and the page asked of
    // its grouped orders, each its groups and the told-apart orders it stands
    // for), and plays (index, tiles, and over the page, results and margins;
    // under a reply model, both walked at once, each model's too)
    pub fn endgame_bag_orders(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let (clock, memory) = (self.host.clock, self.host.held);
        let (plays, from, count, ms) = bag_orders_request(req_str)?;
        let started = clock();
        let mut stopped = false;
        let mut out_of_memory = false;
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        let endgame = endgames
            .live
            .get_mut(&handle)
            .ok_or_else(|| no_endgame(handle))?;
        if endgame.peg_bag.is_none() {
            return Err("endgame_bag_orders: only with tiles in the bag".into());
        }
        // the answer's two lists, written as they are made, in the frozen
        // order of their fields
        let (mut classes, mut played) = (String::new(), String::new());
        let mut listed = Vec::new();
        for &index in &plays {
            let play = (endgame.candidate(index))
                .ok_or_else(|| format!("plays: no candidate {index} in the last answer"))?;
            let tiles = tiles_played(&play);
            let Some(progress) = endgame.peg_bag.as_mut() else {
                return Err("endgame_bag_orders: only with tiles in the bag".into());
            };
            let class = progress.draw_class(&play);
            let total = progress.class_count(class);
            let from = from.min(total);
            let to = count.map_or(total, |count| from.saturating_add(count).min(total));
            if !listed.contains(&tiles) {
                listed.push(tiles);
                if !classes.is_empty() {
                    classes.push(',');
                }
                classes.push_str(&format!(r#"{{"tiles":{tiles},"total":{total},"orders":["#));
                let mut first_order = true;
                progress.class_orders(class, from, |at, first, rest, told, deals| {
                    if at >= to {
                        return false;
                    }
                    if !first_order {
                        classes.push(',');
                    }
                    first_order = false;
                    classes.push_str(r#"{"groups":["#);
                    let mut groups = 0;
                    let mut group = |tiles: &[u8]| {
                        if groups > 0 {
                            classes.push(',');
                        }
                        groups += 1;
                        classes.push('[');
                        for (i, tile) in tiles.iter().enumerate() {
                            if i > 0 {
                                classes.push(',');
                            }
                            classes.push_str(&tile.to_string());
                        }
                        classes.push(']');
                    };
                    if !first.is_empty() {
                        group(first);
                    }
                    for tile in rest {
                        group(std::slice::from_ref(tile));
                    }
                    let count = endgame::BigInt::product(deals, told.into());
                    classes.push_str(&format!(r#"],"count":{count}}}"#));
                    true
                });
                classes.push_str("]}");
            }
            // the time asked less what the plays before took, the walk stopped
            // once it is spent
            let spent = clock().saturating_sub(started);
            let time = ms.and_then(time_of).map(|time| time.saturating_sub(spent));
            let (kept, stop) = endgame.bag_orders(&play, from..to, clock, memory, time)?;
            if let Some(by_cap) = stop {
                stopped = true;
                out_of_memory |= by_cap;
            }
            // none kept: the cap refused the walk room, every order unwalked
            let results = kept.map(|kept| &endgame.orders[kept]);
            if !played.is_empty() {
                played.push(',');
            }
            played.push_str(&format!(r#"{{"index":{index},"tiles":{tiles},"#));
            let all = results.map(|results| (&results.outcomes[..], &results.leads[..]));
            push_bag_results(&mut played, "", all, from..to)?;
            // under a reply model, each model's results and margins too
            let progress = endgame.peg_bag.as_ref();
            if progress.is_some_and(|progress| progress.walks_both_replies()) {
                let models = results.map(|results| [&results.adversarial, &results.cooperative]);
                for (i, name) in ["adversarial", "cooperative"].into_iter().enumerate() {
                    let all = models.map(|models| (&models[i].outcomes[..], &models[i].leads[..]));
                    played.push(',');
                    push_bag_results(&mut played, name, all, from..to)?;
                }
            }
            played.push('}');
        }
        let stopped =
            serde_json::to_string(&stopped_by(!stopped, out_of_memory)).map_err(err_to_str)?;
        Ok(format!(
            r#"{{"classes":[{classes}],"plays":[{played}],"stopped":{stopped}}}"#
        ))
    }
}

// a play's results and margins over the orders at, as endgame_bag_orders
// writes them (named for a reply model: results_<name>, margins_<name>), each
// order "?" with margin 0 where none are kept
fn push_bag_results(
    played: &mut String,
    name: &str,
    all: Option<(&[u8], &[i32])>,
    at: std::ops::Range<usize>,
) -> Result<(), String> {
    let suffix = if name.is_empty() { "" } else { "_" };
    played.push_str(r#""results"#);
    played.push_str(suffix);
    played.push_str(name);
    played.push_str(r#"":""#);
    for i in at.clone() {
        let outcome = all.and_then(|(outcomes, _)| outcomes.get(i));
        played.push(outcome.map_or('?', |&outcome| outcome as char));
    }
    played.push_str(r#"","margins"#);
    played.push_str(suffix);
    played.push_str(name);
    played.push_str(r#"":["#);
    for i in at.clone() {
        if i > at.start {
            played.push(',');
        }
        let lead = all.and_then(|(_, leads)| leads.get(i));
        let margin = points(equity::Equity::new(lead.copied().unwrap_or(0)));
        played.push_str(&serde_json::to_string(&margin).map_err(err_to_str)?);
    }
    played.push(']');
    Ok(())
}

impl<K: PageKind> Page<K> {
    // an endgame let go, with its table and the tables it holds
    pub fn endgame_free(&self, handle: u32) -> Result<(), String> {
        let mut endgames = self.endgames.lock().map_err(err_to_str)?;
        endgames
            .live
            .remove(&handle)
            .map(|_| ())
            .ok_or_else(|| no_endgame(handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Kind = Words;
    type Rules = CachedRules<Kind>;
    type Movegen = <Kind as GameKind>::Moves;

    thread_local! {
        // the time in milliseconds that this thread's page reads next as its
        // now and as its clock, how far a read moves each, and the bytes it is
        // told are held and its memory's size
        static NOW: std::cell::Cell<[f64; 2]> = const { std::cell::Cell::new([0.0; 2]) };
        static CLOCK: std::cell::Cell<[f64; 2]> = const { std::cell::Cell::new([0.0; 2]) };
        static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static SIZE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn read(time: &std::cell::Cell<[f64; 2]>) -> f64 {
        let [at, tick] = time.get();
        time.set([at + tick, tick]);
        at
    }

    static PAGE: std::sync::LazyLock<Page<Kind>> = std::sync::LazyLock::new(|| {
        let host = Host {
            now: || NOW.with(read),
            clock: || std::time::Duration::from_secs_f64(CLOCK.with(read) / 1000.0),
            held: || HELD.get(),
            size: || SIZE.get(),
        };
        let rules = [
            (
                "CrosswordGame",
                game_config::make_english_game_config as fn() -> _,
            ),
            ("WordSmog", game_config::make_jumbled_english_game_config),
            (
                "CrosswordGameSuper",
                game_config::make_super_english_game_config,
            ),
            ("CrosswordGame/german", game_config::make_german_game_config),
            (
                "CrosswordGame/spanish",
                game_config::make_spanish_game_config,
            ),
        ];
        Page::new(host, rules.map(|(name, make)| (name.into(), make()))).unwrap()
    });

    fn page() -> &'static Page<Kind> {
        &PAGE
    }

    // asks on a clock that reads 0, 1, 2, ... ms, then lets it stand
    fn ticking<T>(ask: impl FnOnce() -> T) -> T {
        CLOCK.set([0.0, 1.0]);
        let answer = ask();
        CLOCK.set([CLOCK.get()[0], 0.0]);
        answer
    }

    // the same of its now
    fn timed<T>(ask: impl FnOnce() -> T) -> T {
        NOW.set([0.0, 1.0]);
        let answer = ask();
        NOW.set([NOW.get()[0], 0.0]);
        answer
    }

    // asks with these bytes held, and a memory of this size
    fn holding<T>(held: usize, size: usize, ask: impl FnOnce() -> T) -> T {
        let (was_held, was_size) = (HELD.replace(held), SIZE.replace(size));
        let answer = ask();
        HELD.set(was_held);
        SIZE.set(was_size);
        answer
    }

    thread_local! {
        // the bytes this thread's allocations may still take, held less freed:
        // all there are (usize::MAX, never counted down), unless a test sets
        // it to refuse this thread alone (refusing_from), whatever other
        // threads hold
        static ROOM: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }

    // this thread's room less taken bytes and plus given ones, where it counts
    #[inline(always)]
    fn spend(taken: usize, given: usize) {
        let room = ROOM.get();
        if room != usize::MAX {
            ROOM.set((room - taken).saturating_add(given).min(usize::MAX - 1));
        }
    }

    // every allocation counted off its thread's room, and refused past it
    struct Refusing;

    // safety: every method hands its arguments, unchanged, to System's, or
    // gives null, as an allocator with no room does
    unsafe impl std::alloc::GlobalAlloc for Refusing {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            if layout.size() > ROOM.get() {
                return std::ptr::null_mut();
            }
            // safety: the caller's layout, under the contract alloc's caller
            // keeps, passed through.
            let p = unsafe { std::alloc::System.alloc(layout) };
            if !p.is_null() {
                spend(layout.size(), 0);
            }
            p
        }

        unsafe fn dealloc(&self, p: *mut u8, layout: std::alloc::Layout) {
            // safety: a block this allocator (that is, System) gave, with its
            // layout, as dealloc's caller promises.
            unsafe { std::alloc::System.dealloc(p, layout) };
            spend(0, layout.size());
        }

        unsafe fn realloc(
            &self,
            p: *mut u8,
            layout: std::alloc::Layout,
            new_size: usize,
        ) -> *mut u8 {
            // the whole new size asked, as the old block is held until it
            // moves
            if new_size > ROOM.get() {
                return std::ptr::null_mut();
            }
            // safety: a block System gave with layout, and a new size
            // realloc's caller vouches for, passed through.
            let q = unsafe { std::alloc::System.realloc(p, layout, new_size) };
            if !q.is_null() {
                spend(
                    new_size.saturating_sub(layout.size()),
                    layout.size().saturating_sub(new_size),
                );
            }
            q
        }
    }

    #[global_allocator]
    static ALLOCATOR: Refusing = Refusing;

    #[test]
    fn the_answer_pool_retains_the_previous_size_until_it_stays_small() {
        let rules = Rules::new(game_config::make_english_game_config()).unwrap();
        let ordinary = "reply".repeat(1024);
        assert!(try_json_kept(&rules, &ordinary).unwrap().is_some());
        let capacity = || rules.answers.lock().unwrap()[0].capacity();
        let large = capacity();
        assert_eq!(try_json_kept(&rules, &2).unwrap().as_deref(), Some("2"));
        assert_eq!(capacity(), large);
        assert!(try_json_kept(&rules, &ordinary).unwrap().is_some());
        assert_eq!(capacity(), large);
        assert!(try_json_kept(&rules, &2).unwrap().is_some());
        assert!(try_json_kept(&rules, &2).unwrap().is_some());
        assert!(capacity() < large);
    }

    // english tiles
    const A: u8 = 1;
    const C: u8 = 3;
    const E: u8 = 5;
    const S: u8 = 19;
    const T: u8 = 20;

    // a lexicon of a few words cached under this name, beside the rules and
    // the empty leaves startup caches
    fn tiny_lexicon(name: &str) {
        tiny_lexicon_for(name, false);
    }

    // the same, for jumbled rules as well: a graph of the words' alphagrams
    fn tiny_lexicon_for(name: &str, jumbled: bool) {
        let mut words = [
            &[A, T][..],
            &[T, A],
            &[A, S],
            &[E, S],
            &[E, T],
            &[C, A, T],
            &[A, C, T],
            &[C, A, T, S],
            &[S, C, A, T],
            &[A, C, T, S],
            &[E, A, T],
            &[A, T, E],
            &[T, E, A],
            &[E, T, A],
            &[E, A, T, S],
            &[S, E, A, T],
            &[T, E, A, S],
            &[S, A, T],
            &[S, E, T],
        ]
        .iter()
        .map(|&word| word.into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = if jumbled {
            build::build(
                build::BuildContent::DawgOnly,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &build::make_alphagrams(&words).unwrap(),
            )
        } else {
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
        }
        .unwrap();
        let graph = Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
            piece.copy_from_slice(&bytes[at..at + piece.len()])
        })
        .unwrap();
        page()
            .kwgs
            .write()
            .unwrap()
            .insert(name.into(), CachedKwg::new(graph).into());
    }

    // an empty board but for CAT across row 7 from column 6, as json
    fn cat_board() -> String {
        let mut board = vec![vec![0i8; 15]; 15];
        board[7][6] = C as i8;
        board[7][7] = A as i8;
        board[7][8] = T as i8;
        serde_json::to_string(&board).unwrap()
    }

    // a request as json: the fields given (a json object), and every other one
    // as rest has it
    fn sent(rest: serde_json::Value, given: &str) -> String {
        let mut request = rest;
        let given = serde_json::from_str::<serde_json::Value>(given).unwrap();
        for (field, value) in given.as_object().unwrap() {
            request[field] = value.clone();
        }
        request.to_string()
    }

    // each a request of its kind as json: the fields given, and every other
    // one at the value that turns its option off
    fn infer_request(given: &str) -> String {
        sent(
            serde_json::json!({"list": 0, "weigh_passes": false, "inferred": null, "put_back": [], "ms": null}),
            given,
        )
    }

    fn sim_new_request(given: &str) -> String {
        sent(
            serde_json::json!({
                "shortlist": null, "known": [], "kept": [], "inferred": null,
                "opponents_pass": false, "seed": null, "part": 0, "parts": 1,
                "max_memory_mb": null, "pruned": false, "positional": null,
                "endgame_search": null, "emptying_search": null, "exact_emptying": false,
                "exact_split": 0,
                "opponent_unknown": [], "compare_random": false, "stratified": true,
                "rack_whole": true,
            }),
            given,
        )
    }

    fn sim_step_request(given: &str) -> String {
        sent(
            serde_json::json!({
                "iterations": null, "ms": null, "prune_every": null, "prune_z": null,
                "prune_decided": null, "against": null, "against_id": null,
                "compact": false, "max_memory_mb": null,
            }),
            given,
        )
    }

    fn threats_request(given: &str) -> String {
        sent(
            serde_json::json!({
                "rack": [], "unseen": null, "known": [], "kept": [], "inferred": null,
                "count": null, "ms": null, "seed": null, "square": null,
            }),
            given,
        )
    }

    fn threats_step_request(given: &str) -> String {
        sent(
            serde_json::json!({"ms": null, "count": null, "square": null}),
            given,
        )
    }

    fn endgame_new_request(given: &str) -> String {
        sent(
            serde_json::json!({
                "shortlist": null, "root_ids": null, "known": [], "max_memory_mb": null,
                "root_moves": null, "reserve_mb": null, "pruned": false, "model": null,
                "exchanges": null, "warm_from": null, "part": null, "estimates": false,
                "cuts": null, "mover_unknown": 0,
            }),
            given,
        )
    }

    fn endgame_step_request(given: &str) -> String {
        sent(
            serde_json::json!({
                "ms": null, "priority": null, "first_moves_ms": null, "draws_of": null,
                "draws_range": null, "drawn_range": null, "candidates_range": null,
                "brief": false,
            }),
            given,
        )
    }

    // a play as a sim play: no bonus, not challenged off
    fn sim_play(play: &str) -> String {
        sent(
            serde_json::json!({"bonus": 0, "challenged_off": false}),
            play,
        )
    }

    #[test]
    fn hooks_give_the_letters_that_fit_every_empty_square_beside_a_tile() {
        tiny_lexicon("tiny-hooks");
        let req = format!(
            r#"{{"board":{},"lexicon":"tiny-hooks","rules":"CrosswordGame"}}"#,
            cat_board()
        );
        let answer =
            serde_json::from_str::<serde_json::Value>(&page().hooks(&req).unwrap()).unwrap();
        // every empty square beside CAT, row by row. Above C nothing makes a
        // word down; above A, T (ta); above T, A or E (at, et); left of CAT, S
        // (scat); right of it, S (cats); below C nothing; below A, S or T (as,
        // at); below T, A (ta)
        assert_eq!(
            answer,
            serde_json::json!({"squares": [
                {"row": 6, "col": 6, "across": null, "down": []},
                {"row": 6, "col": 7, "across": null, "down": [T]},
                {"row": 6, "col": 8, "across": null, "down": [A, E]},
                {"row": 7, "col": 5, "across": [S], "down": null},
                {"row": 7, "col": 9, "across": [S], "down": null},
                {"row": 8, "col": 6, "across": null, "down": []},
                {"row": 8, "col": 7, "across": null, "down": [S, T]},
                {"row": 8, "col": 8, "across": null, "down": [A]},
            ]})
        );
    }

    // the same under jumbled rules, on a graph of the words' alphagrams: a
    // run's tiles and the letter make a word in any order, so above A, S as
    // well as T (as), and below T, E as well as A (et)
    #[test]
    fn hooks_under_jumbled_rules_take_the_letters_in_any_order() {
        tiny_lexicon_for("tiny-hooks-jumbled", true);
        let req = format!(
            r#"{{"board":{},"lexicon":"tiny-hooks-jumbled","rules":"WordSmog"}}"#,
            cat_board()
        );
        let answer =
            serde_json::from_str::<serde_json::Value>(&page().hooks(&req).unwrap()).unwrap();
        assert_eq!(
            answer,
            serde_json::json!({"squares": [
                {"row": 6, "col": 6, "across": null, "down": []},
                {"row": 6, "col": 7, "across": null, "down": [S, T]},
                {"row": 6, "col": 8, "across": null, "down": [A, E]},
                {"row": 7, "col": 5, "across": [S], "down": null},
                {"row": 7, "col": 9, "across": [S], "down": null},
                {"row": 8, "col": 6, "across": null, "down": []},
                {"row": 8, "col": 7, "across": null, "down": [S, T]},
                {"row": 8, "col": 8, "across": null, "down": [A, E]},
            ]})
        );
    }

    // a sim of this board, seed 7, scores level, with what more is given; its
    // plies wolges's own sims' unless that gives them
    fn sim_of(lexicon: &str, board: &str, more: &str) -> u32 {
        tiny_lexicon(lexicon);
        let plies = if more.contains(r#""plies""#) {
            String::new()
        } else {
            format!(r#","plies":{}"#, move_picker::DEFAULT_NUM_SIM_PLIES)
        };
        page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[{S},{E},{A},{T}],"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"seed":7{plies}{more}}}"#
        )))
        .unwrap()
    }

    // S hooked onto CAT, making CATS
    const CATS: &str = r#"{"action":"play","down":false,"lane":7,"idx":6,"word":[0,0,0,19],"bonus":0,"challenged_off":false}"#;
    // a pass
    const PASS: &str = r#"{"action":"exchange","tiles":[]}"#;
    // A above T, making AT down
    const AT: &str = r#"{"action":"play","down":true,"lane":8,"idx":6,"word":[1,0],"bonus":0,"challenged_off":false}"#;
    // S before CAT, making SCAT
    const SCAT: &str = r#"{"action":"play","down":false,"lane":7,"idx":5,"word":[19,0,0,0],"bonus":0,"challenged_off":false}"#;

    #[test]
    fn analysis_refuses_malformed_plays_before_scoring() {
        let lexicon = "bad-analysis-plays";
        let sim = sim_of(lexicon, &cat_board(), "");
        let bad = serde_json::json!({
            "action":"play", "down":false, "lane":7, "idx":6,
            "word":[0, 0, 0, -128], "score":0, "bonus":0, "challenged_off":false,
        });
        let err = page()
            .sim_change(sim, &format!("[{bad}]"), SimChange::Add)
            .unwrap_err();
        assert!(err.contains("invalid blank tile"), "{err}");
        page().sim_free(sim).unwrap();

        let mut request = serde_json::json!({
            "rack":[S, E, A, T], "board":report(&cat_board()),
            "lexicon":lexicon, "leave":"noleave", "rules":"CrosswordGame",
            "play":bad, "fuzz":3.0, "list":0, "weigh_passes":false, "inferred":null,
            "put_back":[], "ms":null,
        });
        let err = page().infer(&request.to_string()).unwrap_err();
        assert!(err.contains("invalid blank tile"), "{err}");
        for (play, error) in [
            (
                serde_json::json!({
                    "action":"play", "down":false, "lane":-1, "idx":6, "word":[A,S],
                    "bonus":0, "challenged_off":false,
                }),
                "outside the board",
            ),
            (
                serde_json::json!({
                    "action":"play", "down":true, "lane":7, "idx":14, "word":[A,S],
                    "bonus":0, "challenged_off":false,
                }),
                "outside the board",
            ),
            (
                serde_json::json!({
                    "action":"play", "down":false, "lane":7, "idx":6, "word":[127,S],
                    "bonus":0, "challenged_off":false,
                }),
                "outside the alphabet",
            ),
            (
                serde_json::json!({
                    "action":"exchange", "tiles":[0,0,0,0,0,0,0,0],
                }),
                "at most 7",
            ),
        ] {
            request["play"] = play;
            let err = page().infer(&request.to_string()).unwrap_err();
            assert!(err.contains(error), "{err}");
        }

        let mut bad_score = bad.clone();
        bad_score["word"] = serde_json::json!([0, 0, 0, S]);
        bad_score["score"] = serde_json::json!(i32::MAX);
        request["plays"] = serde_json::json!([bad, bad_score, report(PASS)]);
        let result = report(&page().play_score(&request.to_string()).unwrap());
        assert_eq!(result[0]["error"], "invalid blank tile");
        assert_eq!(result[1]["error"], "score out of range");
        assert_eq!(result[2]["result"], "scored");
    }

    // a play added again, in the same call or a later one, answers the id it
    // has, a new one the next id
    #[test]
    fn a_shortlist_answers_a_play_added_again_by_its_id() {
        let lexicon = "shortlist-again";
        tiny_lexicon(lexicon);
        let position = serde_json::json!({
            "rack": [T, A, S, E],
            "board": report(&cat_board()),
            "lexicon": lexicon,
            "rules": "CrosswordGame",
        });
        let shortlist = page().shortlist_new(&position.to_string()).unwrap();
        let swap = format!(r#"{{"action":"exchange","tiles":[{T}]}}"#);
        assert_eq!(
            page()
                .shortlist_add(shortlist, &format!("[{swap},{swap},{CATS}]"))
                .unwrap(),
            [0, 0, 1]
        );
        assert_eq!(
            page()
                .shortlist_add(shortlist, &format!("[{CATS},{PASS},{swap},{PASS}]"))
                .unwrap(),
            [1, 2, 0, 2]
        );
        let plays = report(&page().shortlist_plays(shortlist).unwrap());
        assert_eq!(plays.as_array().unwrap().len(), 3, "{plays}");
        let mut plus5 = report(CATS);
        plus5["bonus"] = serde_json::json!(5);
        let mut off = report(CATS);
        off["challenged_off"] = serde_json::json!(true);
        assert_eq!(
            page()
                .shortlist_add(shortlist, &format!("[{plus5},{off}]"))
                .unwrap(),
            [1, 1]
        );
        page().shortlist_free(shortlist).unwrap();
    }

    // an id given twice in one call is changed once, the second time found as
    // the first left it: added, then running; removed, then absent. A removal
    // keeps the others in their order, and an id removed may be added again
    #[test]
    fn a_sim_changes_an_id_given_twice_once() {
        let lexicon = "sim-ids-twice";
        tiny_lexicon(lexicon);
        let request = serde_json::json!({
            "rack": [S, E, A, T], "board": report(&cat_board()), "lexicon": lexicon,
            "rules": "CrosswordGame", "leave": "noleave", "scores": [0, 0], "turn": 0,
            "zero_turns": 0, "pass_turns": 0, "plies": 2, "seed": 7,
        });
        let shortlist = page().shortlist_new(&request.to_string()).unwrap();
        let swap = format!(r#"{{"action":"exchange","tiles":[{T}]}}"#);
        let ids = page()
            .shortlist_add(shortlist, &format!("[{CATS},{PASS},{swap}]"))
            .unwrap();
        let mut request = request;
        request["shortlist"] = serde_json::json!(shortlist);
        let sim = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        let change = |ids: &[u32], change| page().sim_change_ids(sim, ids, change).unwrap();
        let (cats, pass, swap) = (ids[0], ids[1], ids[2]);
        assert_eq!(
            change(&[cats, cats, pass, swap], SimChange::Add),
            [0, 1, 0, 0]
        );
        assert_eq!(change(&[pass, pass, swap], SimChange::Remove), [1, 0, 1]);
        assert_eq!(change(&[cats, pass, swap], SimChange::Pause), [1, 0, 0]);
        assert_eq!(change(&[swap, cats], SimChange::Add), [0, 2]);
        let answer = report(
            &page()
                .sim_step(
                    sim,
                    &sim_step_request(r#"{"iterations":0,"prune":false,"compact":true}"#),
                )
                .unwrap(),
        );
        let order = (answer["candidates"].as_array().unwrap().iter())
            .map(|candidate| candidate["id"].clone())
            .collect::<Vec<_>>();
        assert_eq!(order, [serde_json::json!(cats), serde_json::json!(swap)]);
        page().sim_free(sim).unwrap();
        page().shortlist_free(shortlist).unwrap();
    }

    #[test]
    fn a_sim_pins_and_unpins_by_id() {
        let lexicon = "sim-ids-pin";
        tiny_lexicon(lexicon);
        let request = serde_json::json!({
            "rack": [S, E, A, T], "board": report(&cat_board()), "lexicon": lexicon,
            "rules": "CrosswordGame", "leave": "noleave", "scores": [0, 0], "turn": 0,
            "zero_turns": 0, "pass_turns": 0, "plies": 2, "seed": 7,
        });
        let shortlist = page().shortlist_new(&request.to_string()).unwrap();
        let ids = page()
            .shortlist_add(shortlist, &format!("[{CATS},{PASS}]"))
            .unwrap();
        let mut request = request;
        request["shortlist"] = serde_json::json!(shortlist);
        let sim = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        let change = |ids: &[u32], change| page().sim_change_ids(sim, ids, change).unwrap();
        let (cats, pass) = (ids[0], ids[1]);
        assert_eq!(change(&[cats], SimChange::Add.into()), [0]);
        assert_eq!(change(&[cats, pass], sim::SimChange::Pin), [1, 0]);
        assert_eq!(change(&[cats], sim::SimChange::Unpin), [1]);
        let answer = report(
            &page()
                .sim_step(
                    sim,
                    &sim_step_request(r#"{"iterations":0,"prune":false,"compact":true}"#),
                )
                .unwrap(),
        );
        let pinned = (answer["candidates"].as_array().unwrap().iter())
            .map(|candidate| (candidate["id"].clone(), candidate.get("pinned").cloned()))
            .collect::<Vec<_>>();
        assert_eq!(
            pinned,
            [
                (serde_json::json!(cats), None),
                (serde_json::json!(pass), Some(serde_json::json!(true))),
            ]
        );
        page().sim_free(sim).unwrap();
        page().shortlist_free(shortlist).unwrap();
    }

    #[test]
    fn sim_and_shortlist_keep_the_same_moves_by_id() {
        let lexicon = "sim-shortlist";
        tiny_lexicon(lexicon);
        let board = cat_board();
        let position = serde_json::json!({
            "rack": [T, A, S, E],
            "board": report(&board),
            "lexicon": lexicon,
            "rules": "CrosswordGame",
        });
        let shortlist = page().shortlist_new(&position.to_string()).unwrap();
        let candidates = format!("[{CATS},{PASS}]");

        let bad = format!(
            r#"[{PASS},{{"action":"play","down":false,"lane":7,"idx":6,"word":[0,0,0,-128],"bonus":0,"challenged_off":false}}]"#
        );
        assert!(page().shortlist_add(shortlist, &bad).is_err());
        assert_eq!(
            report(&page().shortlist_plays(shortlist).unwrap()),
            serde_json::json!([])
        );
        let ids = page().shortlist_add(shortlist, &candidates).unwrap();
        assert_eq!(ids, [0, 1]);
        assert_eq!(
            page()
                .shortlist_add(shortlist, &format!("[{PASS},{CATS},{PASS}]"))
                .unwrap(),
            [1, 0, 1]
        );
        let canonical = report(&page().shortlist_plays(shortlist).unwrap());

        let mut request = position;
        request["rack"] = serde_json::json!([S, E, A, T]);
        request["leave"] = serde_json::json!("noleave");
        request["scores"] = serde_json::json!([0, 0]);
        request["turn"] = serde_json::json!(0);
        request["zero_turns"] = serde_json::json!(0);
        request["pass_turns"] = serde_json::json!(0);
        request["plies"] = serde_json::json!(2);
        request["seed"] = serde_json::json!(7);
        let legacy = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        page()
            .sim_change(legacy, &candidates, SimChange::Add)
            .unwrap();

        request["shortlist"] = serde_json::json!(shortlist);
        let sim = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        assert!(
            page()
                .sim_change_ids(sim, &[ids[0], u32::MAX], SimChange::Add)
                .is_err()
        );
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Add).unwrap(),
            [0, 0]
        );
        assert!(
            page()
                .sim_change_ids(sim, &[ids[0], u32::MAX], SimChange::Pause)
                .is_err()
        );
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Pause).unwrap(),
            [1, 1]
        );
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Resume).unwrap(),
            [2, 2]
        );

        let plain = sim_step_request(r#"{"iterations":2,"prune":false}"#);
        let actual = report(&page().sim_step(sim, &plain).unwrap());
        assert_eq!(actual, report(&page().sim_step(legacy, &plain).unwrap()));
        let mut compact = report(
            &page()
                .sim_step(
                    sim,
                    &sim_step_request(
                        r#"{"iterations":0,"prune":false,"compact":true,"against_id":1}"#,
                    ),
                )
                .unwrap(),
        );
        for (i, candidate) in compact["candidates"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            let full = &actual["candidates"][i]["play"];
            assert_eq!(candidate["id"], ids[i]);
            let body = candidate.as_object_mut().unwrap();
            assert!(!body.contains_key("play"));
            assert_eq!(body["static_equity"].as_f64(), full["equity"].as_f64());
            assert_eq!(canonical[i]["action"], full["action"]);
            assert!(body.contains_key("against"));
        }

        request["rack"] = serde_json::json!([S, E, A]);
        assert!(
            page()
                .sim_new(&sim_new_request(&request.to_string()))
                .unwrap_err()
                .contains("differ")
        );
        page().shortlist_free(shortlist).unwrap();
        assert!(page().shortlist_plays(shortlist).is_err());
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Remove).unwrap(),
            [1, 1]
        );
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Remove).unwrap(),
            [0, 0]
        );
        page().sim_free(sim).unwrap();
        page().sim_free(legacy).unwrap();
    }

    // a sim of CAT's board with CATS and a pass as its candidates
    fn cat_sim(lexicon: &str) -> u32 {
        let sim = sim_of(lexicon, &cat_board(), "");
        sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        sim
    }

    // a pass's equities on the sim's next iterations, which say what racks the
    // opponent drew on them
    fn rolled(handle: u32, iterations: usize) -> Vec<f64> {
        sim_add(handle, &format!("[{PASS}]")).unwrap();
        step(
            handle,
            &format!(r#"{{"iterations":{iterations},"prune":false}}"#),
        );
        let sims = page().sims.lock().unwrap();
        let mut order = Vec::new();
        let mut candidates = sims.live[&handle].sim.candidates_in(&mut order);
        let pass = candidates
            .find(|c| matches!(c.play, movegen::Play::Exchange { .. }))
            .unwrap();
        pass.equities[pass.equities.len() - iterations..].to_vec()
    }

    fn report(answer: &str) -> serde_json::Value {
        serde_json::from_str(answer).unwrap()
    }

    fn step(sim: u32, req: &str) -> serde_json::Value {
        report(&page().sim_step(sim, &sim_step_request(req)).unwrap())
    }

    // a step's fields to prune as wolges's own sims prune (every PRUNE_CADENCE
    // iterations, the z of a whole default sim), decided within this margin
    fn pruning(decided: f64) -> String {
        format!(
            r#""prune":true,"prune_every":{},"prune_z":{:?},"prune_decided":{decided:?}"#,
            move_picker::PRUNE_CADENCE,
            move_picker::paired_z(move_picker::DEFAULT_NUM_SIM_ITERS)
        )
    }

    fn sim_add(handle: u32, plays: &str) -> Result<String, String> {
        page().sim_change(handle, plays, SimChange::Add)
    }

    fn states(answer: &serde_json::Value) -> Vec<String> {
        (answer["candidates"].as_array().unwrap().iter())
            .map(|c| c["state"].as_str().unwrap().to_string())
            .collect()
    }

    fn ns(answer: &serde_json::Value) -> Vec<u64> {
        (answer["candidates"].as_array().unwrap().iter())
            .map(|c| c["n"].as_u64().unwrap())
            .collect()
    }

    #[test]
    fn a_sim_stepped_in_parts_is_the_sim_stepped_at_once() {
        let a = cat_sim("tiny-sim-a");
        let b = cat_sim("tiny-sim-b");
        step(a, r#"{"iterations":3,"prune":false}"#);
        let in_parts = step(a, r#"{"iterations":2,"prune":false}"#);
        let at_once = step(b, r#"{"iterations":5,"prune":false}"#);
        assert_eq!(in_parts["iterations"], 5);
        assert_eq!(in_parts["stepped"], 2);
        assert_eq!(at_once["stepped"], 5);
        assert_eq!(in_parts["candidates"], at_once["candidates"]);
        let first = &at_once["candidates"][0];
        assert_eq!(first["n"], 5);
        assert_eq!(first["state"], "running");
        assert_eq!(first["play"]["word"], serde_json::json!([0, 0, 0, S]));
        // the hooked S scores C, A, T, and S: 3, 1, 1, and 1
        assert_eq!(first["play"]["score"], 6);
        // the plies wolges's own sims play by default, each reached by every
        // rollout here, none taking a whole rack: the tiny lexicon's words are
        // four tiles at most
        let plies = first["plies"].as_array().unwrap();
        assert_eq!(plies.len(), move_picker::DEFAULT_NUM_SIM_PLIES);
        for ply in plies {
            assert_eq!(ply["n"], 5);
            assert_eq!(ply["bingo"], 0.0);
        }

        // iterations 0 reads it as it is
        let read = step(b, r#"{"iterations":0,"prune":false}"#);
        assert_eq!(
            (read["iterations"].clone(), read["stepped"].clone()),
            (5.into(), 0.into())
        );
        assert_eq!(read["candidates"], at_once["candidates"]);
        assert_eq!(step(b, r#"{"prune":false}"#), read);
        page().sim_free(a).unwrap();
        page().sim_free(b).unwrap();
    }

    // what a candidate's rollouts come to depends on the seed and the
    // iteration alone, never on the other candidates: so workers may share one
    // sim's candidates out among them
    #[test]
    fn a_candidates_rollouts_are_the_same_whatever_shares_its_sim() {
        let all = cat_sim("tiny-sim-share");
        sim_add(all, &format!("[{AT}]")).unwrap();
        let alone = sim_of("tiny-sim-share", &cat_board(), "");
        sim_add(alone, &format!("[{AT}]")).unwrap();
        let all = step(all, r#"{"iterations":20,"prune":false}"#);
        let alone = step(alone, r#"{"iterations":20,"prune":false}"#);
        assert_eq!(all["candidates"][2], alone["candidates"][0]);
    }

    // a sim run in parts, pooled, is the sim run whole: the same iterations,
    // so the same n and, but for rounding, the same statistics
    #[test]
    fn a_sims_parts_together_are_the_whole_sim() {
        let whole = sim_of("tiny-sim-parts", &cat_board(), "");
        let parts = (0..3)
            .map(|part| {
                sim_of(
                    "tiny-sim-parts",
                    &cat_board(),
                    &format!(r#","part":{part},"parts":3"#),
                )
            })
            .collect::<Vec<_>>();
        for &sim in std::iter::once(&whole).chain(&parts) {
            sim_add(sim, &format!("[{CATS},{PASS},{AT}]")).unwrap();
        }
        let whole = step(whole, r#"{"iterations":12,"prune":false}"#);
        // a part prunes only when asked, so these steps run every candidate
        let parts = (parts.iter())
            .map(|&sim| step(sim, r#"{"iterations":4,"prune":false}"#))
            .collect::<Vec<_>>();
        // the parts' statistics pooled: n summed, the mean n-weighted, and the
        // sum of squares each part's own plus its mean's distance from the
        // whole
        let pooled = |c: usize, stat: &str| {
            let parts = (parts.iter())
                .map(|part| {
                    let one = &part["candidates"][c];
                    (
                        one["n"].as_f64().unwrap(),
                        one[stat]["mean"].as_f64().unwrap(),
                        one[stat]["variance"].as_f64().unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let n = parts.iter().map(|p| p.0).sum::<f64>();
            let mean = parts.iter().map(|p| p.0 * p.1).sum::<f64>() / n;
            let sum_of_squares = (parts.iter())
                .map(|p| p.2 * (p.0 - 1.0) + p.0 * (p.1 - mean).powi(2))
                .sum::<f64>();
            (n, mean, sum_of_squares / (n - 1.0))
        };
        for c in 0..3 {
            let one = &whole["candidates"][c];
            assert_eq!(one["n"], 12);
            for stat in ["win", "equity", "objective"] {
                let (n, mean, variance) = pooled(c, stat);
                assert_eq!(n, 12.0);
                assert!(
                    (mean - one[stat]["mean"].as_f64().unwrap()).abs() < 1e-9,
                    "{c} {stat}"
                );
                assert!(
                    (variance - one[stat]["variance"].as_f64().unwrap()).abs() < 1e-6,
                    "{c} {stat}"
                );
            }
        }
        // each part numbers its iterations apart from the others
        assert_ne!(parts[0]["candidates"], parts[1]["candidates"]);
    }

    // a sim's plies are the caller's: sixteen is no cap, nor is any game's
    // length; each rollout plays on to the game's end once the bag is empty.
    // Every ply is reported, those no rollout reached as empty ones; no later
    // ply counts more rollouts than the one before
    #[test]
    fn a_sim_takes_any_plies_and_reports_each() {
        for plies in [2usize, 20, 1000] {
            let sim = sim_of(
                "tiny-sim-plies",
                &cat_board(),
                &format!(r#","plies":{plies}"#),
            );
            sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
            let answer = step(sim, r#"{"iterations":6,"prune":false}"#);
            assert_eq!(answer["iterations"], 6);
            for candidate in answer["candidates"].as_array().unwrap() {
                let counts = (candidate["plies"].as_array().unwrap().iter())
                    .map(|ply| ply["n"].as_u64().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(counts.len(), plies);
                assert!(counts.windows(2).all(|w| w[0] >= w[1]), "{plies}");
                assert_eq!(Some(counts[0]), candidate["n"].as_u64(), "{plies}");
            }
            page().sim_free(sim).unwrap();
        }
    }

    // "plies": null is every ply to the game's end: each rollout as a sim of
    // more plies than any game here lasts plays it, the answer listing the
    // plies as far as the longest rollout reached
    #[test]
    fn a_sim_of_null_plies_rolls_out_to_the_games_end() {
        let sims = [r#","plies":null"#, r#","plies":1000"#]
            .map(|plies| sim_of("tiny-sim-many", &cat_board(), plies));
        for sim in sims {
            sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        }
        let [many, long] = sims.map(|sim| step(sim, r#"{"iterations":6,"prune":false}"#));
        for sim in sims {
            page().sim_free(sim).unwrap();
        }
        for (m, l) in (many["candidates"].as_array().unwrap().iter())
            .zip(long["candidates"].as_array().unwrap())
        {
            let (m_plies, l_plies) = (
                m["plies"].as_array().unwrap(),
                l["plies"].as_array().unwrap(),
            );
            assert!(m_plies.len() > move_picker::DEFAULT_NUM_SIM_PLIES);
            assert_eq!(m_plies[..], l_plies[..m_plies.len()]);
            assert!(l_plies[m_plies.len()..].iter().all(|ply| ply["n"] == 0));
            for stat in ["n", "win", "equity", "objective"] {
                assert_eq!(m[stat], l[stat], "{stat}");
            }
        }
        // the plies listed end at the longest rollout's last
        assert!(
            (many["candidates"].as_array().unwrap().iter()).any(|c| c["plies"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()["n"]
                != 0)
        );
    }

    // "opponents_pass": every ply of the opponent's in a rollout is a pass
    #[test]
    fn a_sims_opponents_may_pass_every_turn() {
        let sims = [r#","opponents_pass":true"#, ""]
            .map(|more| sim_of("tiny-sim-opponents-pass", &cat_board(), more));
        for sim in sims {
            sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        }
        let [passing, playing] = sims.map(|sim| step(sim, r#"{"iterations":8,"prune":false}"#));
        for sim in sims {
            page().sim_free(sim).unwrap();
        }
        // the opponent's plies (the first after a candidate, then every other
        // one) with what each scored
        let theirs = |answer: &serde_json::Value| {
            (answer["candidates"].as_array().unwrap().iter())
                .flat_map(|c| c["plies"].as_array().unwrap().iter().step_by(2))
                .map(|ply| {
                    (
                        ply["n"].as_u64().unwrap(),
                        ply["score"]["mean"].as_f64().unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert!(
            theirs(&passing)
                .iter()
                .all(|&(n, score)| n > 0 && score == 0.0)
        );
        assert!(theirs(&playing).iter().any(|&(_, score)| score > 0.0));
    }

    // sim_set changes a live sim's plies and known tiles from the next
    // iteration on, its results kept, and leaves what it is not given
    #[test]
    fn a_live_sims_plies_and_known_tiles_change_its_results_kept() {
        let sim = cat_sim("tiny-sim-set");
        let before = step(sim, r#"{"iterations":4,"prune":false}"#);
        assert_eq!(report(&page().sim_set(sim, "{}").unwrap()), read_sim(sim));
        let set = report(&page().sim_set(sim, r#"{"plies":2}"#).unwrap());
        for (now, was) in (set["candidates"].as_array().unwrap().iter())
            .zip(before["candidates"].as_array().unwrap())
        {
            for stat in ["n", "win", "equity", "objective"] {
                assert_eq!(now[stat], was[stat], "{stat}");
            }
            assert_eq!(
                now["plies"].as_array().unwrap()[..],
                was["plies"].as_array().unwrap()[..2]
            );
        }
        let after = step(sim, r#"{"iterations":4,"prune":false}"#);
        assert_eq!(ns(&after), vec![8, 8]);
        for candidate in after["candidates"].as_array().unwrap() {
            let plies = candidate["plies"].as_array().unwrap();
            assert_eq!(plies.len(), 2);
            assert!(plies.iter().all(|ply| ply["n"] == 8));
        }
        // and those four iterations rolled out as a sim of two plies does
        let two = sim_of("tiny-sim-set", &cat_board(), r#","plies":2"#);
        sim_add(two, &format!("[{CATS},{PASS}]")).unwrap();
        step(two, r#"{"iterations":8,"prune":false}"#);
        {
            let sims = page().sims.lock().unwrap();
            let (mut order, mut fresh_order) = (Vec::new(), Vec::new());
            for (now, fresh) in (sims.live[&sim].sim.candidates_in(&mut order))
                .zip(sims.live[&two].sim.candidates_in(&mut fresh_order))
            {
                assert_eq!(now.equities[4..], fresh.equities[4..]);
                assert_ne!(now.equities[..4], fresh.equities[..4]);
            }
        }
        page().sim_free(two).unwrap();

        // the opponent holds the known tiles each iteration from now on
        page()
            .sim_set(sim, &format!(r#"{{"known":[{E},{E},0]}}"#))
            .unwrap();
        let holding = sim_of(
            "tiny-sim-set",
            &cat_board(),
            &format!(r#","plies":2,"known":[{E},{E},0]"#),
        );
        rolled(holding, 8);
        assert_eq!(rolled(sim, 20), rolled(holding, 20));
        page().sim_free(holding).unwrap();
        // more than are unseen: refused, and nothing changes
        let read = read_sim(sim);
        let err = page()
            .sim_set(sim, r#"{"plies":3,"known":[0,0,0]}"#)
            .unwrap_err();
        assert!(err.starts_with("known: "), "{err}");
        assert_eq!(read_sim(sim), read);
        page().sim_free(sim).unwrap();
    }

    // a sim as a step of no iterations reads it
    fn read_sim(sim: u32) -> serde_json::Value {
        step(sim, r#"{"iterations":0,"prune":false}"#)
    }

    // the tests that infer, one at a time, since infer holds one set of tables
    // and a test reads which
    static INFER_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn one_infer_test() -> std::sync::MutexGuard<'static, ()> {
        INFER_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // a late board to infer on: the watcher's rack (S E A T) and fourteen
    // tiles unseen, CATS's S among them, off the board, so the opponent's
    // leaves are few to weigh, the bag still holding seven, so they may
    // exchange
    fn infer_board() -> String {
        late_board(&[S, E, A, T, A, C, E, E, S, T, B, D, F, G, H, I, I, J])
    }

    // CATS on the late board: S after its CAT
    const LATE_CATS: &str = r#"{"action":"play","down":false,"lane":2,"idx":6,"word":[0,0,0,19],"bonus":0,"challenged_off":false}"#;

    // infer answers as wolges's own inference does, weights made to sum to 1:
    // a new handle each time, the count, and as many of the likeliest as asked
    // (the likeliest first; none unless asked); fuzz the caller's, none below
    // 0; freed once
    #[test]
    fn infer_answers_as_wolges_infers() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer");
        let rack = [S, E, A, T];
        let ask = |more: &str| {
            page().infer(&infer_request(&format!(
                r#"{{"rack":{rack:?},"board":{},"lexicon":"tiny-infer","leave":"noleave","rules":"CrosswordGame","play":{LATE_CATS}{more}}}"#,
                infer_board()
            )))
        };
        let fuzz = infer::FUZZ;
        let answer = ask(&format!(r#","fuzz":{fuzz},"list":{}"#, u32::MAX)).unwrap();

        let Tables {
            kwg,
            klv,
            game_config,
        } = page()
            .tables("tiny-infer", "noleave", "CrosswordGame")
            .unwrap();
        let mut kibitzer = kibitzer::Kibitzer::new();
        let board = serde_json::from_str::<Vec<Vec<i8>>>(&infer_board()).unwrap();
        kibitzer.prepare(&game_config, &rack, &board).unwrap();
        let play = serde_json::from_str::<SimPlay>(LATE_CATS)
            .unwrap()
            .to_play::<Kind>()
            .unwrap();
        let mut wolges = infer::kept_leaves_lean(
            &mut infer::InferTables::new(&game_config, &klv.klv).unwrap(),
            &mut movegen::KurniaMoveGenerator::<u32, false, false>::try_new(&game_config).unwrap(),
            &movegen::BoardSnapshot::new(
                &kibitzer.board_tiles,
                &game_config,
                &movegen::Vocab::bare(&kwg.kwg),
                &klv.klv,
            ),
            &rack,
            &play,
            infer::FUZZ,
            1,
        )
        .unwrap();
        assert!(!wolges.is_empty());
        let total = wolges.iter().map(|(_, weight)| weight).sum::<f64>();
        for (_, weight) in &mut wolges {
            *weight /= total;
        }
        wolges.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let listed = (wolges.into_iter())
            .map(|(tiles, weight)| WeightedLeave { tiles, weight })
            .collect::<Vec<_>>();
        // compared as text, as a weight read back from JSON can be off in its
        // last place
        let handle_of = |answer: &str| report(answer)["handle"].as_u64().unwrap() as u32;
        let want = |handle: u32, n: usize| {
            serde_json::to_string(&InferAnswer {
                handle,
                count: listed.len(),
                leaves: listed[..n].to_vec(),
                tiles: Vec::new(),
                stopped: None,
            })
            .unwrap()
        };
        // the answer as text but its tiles (checked below); a weight read back
        // from JSON can be off in its last place, so the text is compared
        let but_tiles = |answer: &str| {
            let cut = answer.find(r#","tiles":"#).unwrap();
            format!("{}}}", &answer[..cut])
        };
        let first = handle_of(&answer);
        assert_eq!(but_tiles(&answer), but_tiles(&want(first, listed.len())));
        let three = ask(&format!(r#","fuzz":{fuzz},"list":3"#)).unwrap();
        assert_eq!(but_tiles(&three), but_tiles(&want(first + 1, 3)));
        let none = ask(&format!(r#","fuzz":{fuzz}"#)).unwrap();
        assert_eq!(but_tiles(&none), but_tiles(&want(first + 2, 0)));
        // each tile over every leave, however many were listed: the tiles
        // unseen after CATS (its S on the board), a rack of 7 of them; a tile
        // unseen nowhere is {0, 0}, and the prior is the deal's alone
        let mut unseen = kibitzer.available_tally.clone();
        unseen[S as usize] -= 1;
        let total = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let mut packed = infer::PackedLeaves::new();
        for leave in &listed {
            packed.push(&leave.tiles, leave.weight).unwrap();
        }
        let made = inferred::Inferred {
            leaves: std::sync::Arc::new(packed),
            racks: None,
        };
        let mut tiles = Vec::new();
        made.tile_chances(&unseen, 7.min(total), (&mut tiles, &mut Vec::new()));
        for answer in [&answer, &three, &none] {
            let found = report(answer)["tiles"].as_array().unwrap().clone();
            assert_eq!(found.len(), unseen.len());
            for (tile, (found, want)) in found.iter().zip(&tiles).enumerate() {
                let held = found["held"].as_f64().unwrap();
                let prior = found["prior"].as_f64().unwrap();
                assert!((held - want.0).abs() < 1e-9, "{tile}: {found}");
                assert_eq!(prior, want.1, "{tile}");
                let left = total - unseen[tile] as usize;
                let deal = 1.0
                    - inferred::choose(left, 7.min(total)) / inferred::choose(total, 7.min(total));
                assert!((prior - deal).abs() < 1e-12, "{tile}");
                if unseen[tile] == 0 {
                    assert_eq!((held, prior), (0.0, 0.0), "{tile}");
                }
            }
        }
        for handle in first..first + 3 {
            page().infer_free(handle).unwrap();
        }
        let err = page().infer_free(first).unwrap_err();
        assert!(err.starts_with(&format!("inference {first}: ")), "{err}");

        // fuzz is the caller's to give: none below 0
        let err = ask(r#","fuzz":-1"#).unwrap_err();
        assert!(err.contains("fuzz"), "{err}");

        let adjusted = |field: &str, value: serde_json::Value| {
            let mut play = report(LATE_CATS);
            play[field] = value;
            report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":{rack:?},"board":{},"lexicon":"tiny-infer","leave":"noleave","rules":"CrosswordGame","play":{play},"fuzz":{fuzz},"list":{}}}"#,
                    infer_board(),
                    u32::MAX
                )))
                .unwrap(),
            )
        };
        let whole = report(&answer);
        let plus5 = adjusted("bonus", serde_json::json!(5));
        assert_eq!(plus5["leaves"], whole["leaves"]);
        let off = adjusted("challenged_off", serde_json::json!(true));
        let off = off["leaves"].as_array().unwrap();
        let whole = whole["leaves"].as_array().unwrap();
        assert_eq!(off.len(), whole.len());
        let cats = match &play {
            movegen::Play::Place { word, .. } => (word.iter())
                .filter(|&&tile| tile != 0)
                .map(|&tile| if tile & 0x80 != 0 { 0 } else { tile })
                .collect::<Vec<_>>(),
            movegen::Play::Exchange { .. } => unreachable!(),
        };
        let tiles_of = |leave: &serde_json::Value| {
            serde_json::from_value::<Vec<u8>>(leave["tiles"].clone()).unwrap()
        };
        let mut held = off.iter().map(tiles_of).collect::<Vec<_>>();
        let mut want = (whole.iter())
            .map(|leave| {
                let mut tiles = tiles_of(leave);
                tiles.extend_from_slice(&cats);
                tiles.sort_unstable();
                tiles
            })
            .collect::<Vec<_>>();
        held.sort_unstable();
        want.sort_unstable();
        assert_eq!(held, want);
    }

    // a leave table of these leaves (in order) and values, laid out as a klv2
    fn leave_table(leaves: &[(&[u8], f32)]) -> CachedKlv {
        let words = (leaves.iter())
            .map(|&(tiles, _)| tiles.into())
            .collect::<Vec<bites::Bites>>();
        let graph = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((graph.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&graph);
        bytes.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
        for &(_, value) in leaves {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        CachedKlv::new(
            Klv::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
                piece.copy_from_slice(&bytes[at..at + piece.len()])
            })
            .unwrap(),
        )
        .unwrap()
    }

    // a leave table cached again under its name answers infer as it is now,
    // not as the inference tables made from the one before it would; another
    // table's tables, or other rules', take the place of those held; evicted,
    // a table takes its tables along
    #[test]
    fn infer_answers_from_a_leave_table_as_it_is_cached_now() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-again");
        tiny_lexicon_for("tiny-infer-again-jumbled", true);
        // a lexicon and its rules
        const ENGLISH: (&str, &str) = ("tiny-infer-again", "CrosswordGame");
        const JUMBLED: (&str, &str) = ("tiny-infer-again-jumbled", "WordSmog");
        // the late board, with enough in the bag to exchange
        let board = late_board(&[
            S, E, A, T, A, C, E, E, S, T, B, D, F, G, H, I, I, J, D, G, H,
        ]);
        // every leave inferred, the handle freed
        let ask = |leave: &str, (lexicon, rules): (&str, &str)| {
            let answer = report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"{leave}","rules":"{rules}","play":{LATE_CATS},"fuzz":{},"list":{}}}"#,
                    board,
                    infer::FUZZ,
                    u32::MAX
                )))
                .unwrap(),
            );
            page()
                .infer_free(answer["handle"].as_u64().unwrap() as u32)
                .unwrap();
            answer["leaves"].clone()
        };
        let made = |leave: &str, (_, rules): (&str, &str)| {
            (page().infer_tables.lock().unwrap().as_ref())
                .is_some_and(|held| held.leave == leave && held.rules == rules)
        };
        let table = || CachedKlv::new(Klv::empty().unwrap()).unwrap();
        cache_klv("tiny-infer-again".into(), table()).unwrap();
        let before = ask("tiny-infer-again", ENGLISH);
        assert!(made("tiny-infer-again", ENGLISH));
        // the same table under other rules
        ask("tiny-infer-again", JUMBLED);
        assert!(made("tiny-infer-again", JUMBLED));
        // an E alone worth 100 points as a leave: a rack holding one would
        // sooner exchange the rest and keep it than play CATS
        let table = || leave_table(&[(&[E], 100.0)]);
        cache_klv("tiny-infer-again".into(), table()).unwrap();
        assert!(!made("tiny-infer-again", JUMBLED));
        let after = ask("tiny-infer-again", ENGLISH);
        assert_ne!(after, before);
        cache_klv("tiny-infer-fresh".into(), table()).unwrap();
        assert_eq!(after, ask("tiny-infer-fresh", ENGLISH));
        assert!(made("tiny-infer-fresh", ENGLISH) && !made("tiny-infer-again", ENGLISH));
        assert!(page().evict_klv("tiny-infer-fresh").unwrap());
        assert!(!made("tiny-infer-fresh", ENGLISH));
    }

    // an inference exported and imported answers a sim as the original handle
    // does, under classic and jumbled rules, and exports the same bytes again;
    // bytes that do not add up, or carry a weight not finite, are refused
    #[test]
    fn an_imported_inference_sims_as_its_original() {
        let _one = one_infer_test();
        for (rules, jumbled) in [("CrosswordGame", false), ("WordSmog", true)] {
            let lexicon = format!("tiny-infer-share-{rules}");
            tiny_lexicon_for(&lexicon, jumbled);
            let handle = report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","play":{LATE_CATS},"fuzz":{}}}"#,
                    infer_board(),
                    infer::FUZZ
                )))
                .unwrap(),
            )["handle"]
                .as_u64()
                .unwrap() as u32;
            let bytes = page().infer_export(handle).unwrap();
            let imported = page().infer_import(&bytes).unwrap();
            assert_ne!(imported, handle);
            assert_eq!(page().infer_export(imported).unwrap(), bytes, "{rules}");
            let sim = |inferred: u32| {
                let sim = page().sim_new(&sim_new_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"seed":7,"plies":2,"inferred":{inferred}}}"#,
                    infer_board()
                )))
                .unwrap();
                sim_add(sim, &format!("[{PASS}]")).unwrap();
                let answer = step(sim, r#"{"iterations":16,"prune":false}"#);
                page().sim_free(sim).unwrap();
                answer
            };
            assert_eq!(sim(imported), sim(handle), "{rules}");
            page().infer_free(handle).unwrap();
            page().infer_free(imported).unwrap();
            assert!(bytes.len() > 8 + 9, "{rules}");
            let mut long = bytes.clone();
            long.push(0);
            let mut lens = bytes.clone();
            lens[8] = lens[8].wrapping_add(1);
            let mut nan = bytes.clone();
            let at = nan.len() - 8;
            nan[at..].copy_from_slice(&f64::NAN.to_le_bytes());
            for (wrong, said) in [
                (&bytes[..0], "infer_import: the bytes"),
                (&bytes[..7], "infer_import: the bytes"),
                (&bytes[..bytes.len() - 1], "infer_import: the bytes"),
                (&long[..], "infer_import: the bytes"),
                (&lens[..], "infer_import: the bytes"),
                (&nan[..], "infer_import: a leave's weight"),
            ] {
                let err = page().infer_import(wrong).unwrap_err();
                assert!(err.starts_with(said), "{rules}: {err}");
            }
        }
        let empty = page().infer_import(&[0; 8]).unwrap();
        assert_eq!(page().infer_export(empty).unwrap(), [0; 8]);
        page().infer_free(empty).unwrap();
        assert!(
            page()
                .infer_export(empty)
                .unwrap_err()
                .starts_with("inference ")
        );
    }

    // a player's moves inferred one from another by their handles weigh as the
    // library's own chain does: an exchange, a play after it, and a pass after
    // the watcher put a tile back. A move challenged off says nothing of the
    // next, and a handle let go is refused
    #[test]
    fn an_inference_goes_on_from_the_same_players_before_it() {
        let _one = one_infer_test();
        let lexicon = "tiny-infer-chain";
        tiny_lexicon(lexicon);
        let rack = [S, E, A, T];
        const EXCHANGE: &str = r#"{"action":"exchange","tiles":[1,1]}"#;
        let off = LATE_CATS.replace(r#""challenged_off":false"#, r#""challenged_off":true"#);
        let before = serde_json::from_str::<Vec<Vec<i8>>>(&infer_board()).unwrap();
        let mut after = before.clone();
        after[2][9] = S as i8;
        let ask = |board: &[Vec<i8>], play: &str, (from, put_back): (Option<u32>, &[u8])| {
            page().infer(&infer_request(
                &serde_json::json!({
                    "rack": rack, "board": board, "lexicon": lexicon, "leave": "noleave",
                    "rules": "CrosswordGame", "play": report(play), "fuzz": infer::FUZZ,
                    "weigh_passes": true, "inferred": from, "put_back": put_back,
                })
                .to_string(),
            ))
        };
        let handle_of = |answer: Result<String, String>| {
            report(&answer.unwrap())["handle"].as_u64().unwrap() as u32
        };
        let leaves_of = |handle: u32| {
            let made = page().inference_of(handle).unwrap().made.clone();
            (0..made.leaves.len())
                .map(|i| (made.leaves.leave(i).to_vec(), made.leaves.weight(i)))
                .collect::<Vec<_>>()
        };

        let Tables {
            kwg,
            klv,
            game_config,
        } = page().tables(lexicon, "noleave", "CrosswordGame").unwrap();
        let mut tables = infer::InferTables::new(&game_config, &klv.klv).unwrap();
        let mut generator = Movegen::try_new(&game_config).unwrap();
        let mut carried = infer::Carried::default();
        type Step<'a> = (&'a [Vec<i8>], &'a str, &'a [u8]);
        let moves: [Step<'_>; 3] = [
            (&before, EXCHANGE, &[]),
            (&before, LATE_CATS, &[]),
            (&after, PASS, &[T]),
        ];
        let (mut handle, mut handles) = (None, Vec::new());
        for (board, play, put_back) in moves {
            let made = handle_of(ask(board, play, (handle, put_back)));
            let mut kibitzer = kibitzer::Kibitzer::new();
            kibitzer.prepare(&game_config, &rack, board).unwrap();
            let decoded = (serde_json::from_str::<SimPlay>(play).unwrap())
                .to_play::<Kind>()
                .unwrap();
            let mut infer = |held, carried: &mut infer::Carried| {
                let mut leaves = infer::PackedLeaves::new();
                infer::kept_leaves_carried_into_lean(
                    &mut tables,
                    &mut generator,
                    &movegen::BoardSnapshot::new(
                        &kibitzer.board_tiles,
                        &game_config,
                        &movegen::Vocab::bare(&kwg.kwg),
                        &klv.klv,
                    ),
                    &rack,
                    (&decoded, held),
                    infer::InferOptions {
                        fuzz: infer::FUZZ,
                        threads: 1,
                        weigh_passes: true,
                    },
                    (&mut leaves, Some(carried)),
                )
                .unwrap();
                leaves.normalize();
                (0..leaves.len())
                    .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
                    .collect::<Vec<_>>()
            };
            let mut next = infer::Carried::default();
            let want = infer(infer::Held::Kept(&carried, put_back), &mut next);
            let alone = infer(infer::Held::Any, &mut infer::Carried::default());
            assert!(!want.is_empty());
            assert_eq!(leaves_of(made), want, "{play}");
            assert_eq!(want == alone, handle.is_none(), "{play}");
            carried = next;
            handle = Some(made);
            handles.push(made);
        }

        let challenged = handle_of(ask(&before, &off, (Some(handles[0]), &[])));
        let from_challenged = handle_of(ask(&before, LATE_CATS, (Some(challenged), &[])));
        let from_any = handle_of(ask(&before, LATE_CATS, (None, &[])));
        assert_eq!(leaves_of(from_challenged), leaves_of(from_any));
        assert_eq!(
            ask(&before, LATE_CATS, (Some(from_any), &[99])),
            Err("put_back: 99 is no tile of the rules".to_string())
        );
        // one of other rules is refused: another game's, of a play and of an
        // exchange, and one whose bytes hold more of each tile than the game
        let empty = serde_json::json!(vec![[0i8; 21]; 21]);
        let of_super =
            |play: &str| {
                handle_of(page().infer(&infer_request(
                &serde_json::json!({
                    "rack": [], "board": empty, "lexicon": lexicon, "leave": "noleave",
                    "rules": "CrosswordGameSuper", "play": report(play), "fuzz": infer::FUZZ,
                })
                .to_string(),
            )))
            };
        let mut bytes = vec![0u8; 8];
        bytes.extend([1, 1, 27]);
        bytes.extend([200u8; 27]);
        bytes.extend(27u32.to_le_bytes());
        bytes.extend(
            [1.0f64 / 27.0; 27]
                .iter()
                .flat_map(|weight| weight.to_le_bytes()),
        );
        let edited = page().infer_import(&bytes).unwrap();
        const OPENING: &str = r#"{"action":"play","down":false,"lane":10,"idx":9,"word":[3,1,20],"bonus":0,"challenged_off":false}"#;
        for other in [of_super(OPENING), of_super(EXCHANGE), edited] {
            assert_eq!(
                ask(&before, LATE_CATS, (Some(other), &[])),
                Err(format!("inferred: inference {other} is of other rules"))
            );
            page().infer_free(other).unwrap();
        }
        for handle in handles
            .into_iter()
            .chain([challenged, from_challenged, from_any])
        {
            page().infer_free(handle).unwrap();
        }
        assert_eq!(
            ask(&before, LATE_CATS, (Some(challenged), &[])),
            Err(format!(
                "inferred: inference {challenged}: none such, or freed"
            ))
        );
    }

    // with the bag empty there is nothing to infer: the mover holds every tile
    // the watcher cannot see
    #[test]
    fn infer_with_an_empty_bag_answers_no_leaves() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-late");
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        let answer = report(
            &page().infer(&infer_request(&format!(
                r#"{{"rack":{rack:?},"board":{},"lexicon":"tiny-infer-late","leave":"noleave","rules":"CrosswordGame","play":{PASS},"fuzz":{},"list":{}}}"#,
                late_board(&racks),
                infer::FUZZ,
                u32::MAX
            )))
            .unwrap(),
        );
        let handle = answer["handle"].clone();
        // no leaves: each tile's held is its prior, and with three tiles
        // unseen and the bag empty the rack holds them all, A, T and E for
        // certain
        let tiles = (0..27)
            .map(|tile| {
                let p = if [A, T, E].contains(&tile) { 1.0 } else { 0.0 };
                serde_json::json!({"held": p, "prior": p})
            })
            .collect::<Vec<_>>();
        assert_eq!(
            answer,
            serde_json::json!({"handle": handle, "count": 0, "leaves": [], "tiles": tiles, "stopped": null})
        );
        page().infer_free(handle.as_u64().unwrap() as u32).unwrap();
    }

    // a pass infers no leaves unless weigh_passes asks for them
    #[test]
    fn a_pass_infers_leaves_only_with_weigh_passes() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-pass");
        let count = |more: &str| {
            let answer = report(
                &page().infer(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-pass","leave":"noleave","rules":"CrosswordGame","play":{PASS},"fuzz":{},"list":0,"inferred":null,"put_back":[],"ms":null{more}}}"#,
                    cat_board(),
                    infer::FUZZ
                ))
                .unwrap(),
            );
            page()
                .infer_free(answer["handle"].as_u64().unwrap() as u32)
                .unwrap();
            answer["count"].as_u64().unwrap()
        };
        assert_eq!(count(r#","weigh_passes":false"#), 0);
        assert!(count(r#","weigh_passes":true"#) > 0);
    }

    // out of time, infer holds no leaves, and its handle says nothing of the
    // next move; in time, it answers as with no limit
    #[test]
    fn infer_stops_when_its_time_is_up() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-clock");
        const EXCHANGE: &str = r#"{"action":"exchange","tiles":[1,1]}"#;
        let ask = |play: &str, inferred: Option<u64>, ms: Option<f64>| {
            let request = serde_json::json!({
                "rack": [S, E, A, T], "board": report(&infer_board()),
                "lexicon": "tiny-infer-clock", "leave": "noleave", "rules": "CrosswordGame",
                "play": report(play), "fuzz": infer::FUZZ, "list": u32::MAX,
                "weigh_passes": true, "inferred": inferred, "ms": ms,
            });
            timed(|| page().infer(&infer_request(&request.to_string())))
        };
        let answer = |play: &str, inferred: Option<u64>, ms: Option<f64>| {
            let mut answer = report(&ask(play, inferred, ms).unwrap());
            let handle = answer.as_object_mut().unwrap().remove("handle").unwrap();
            (handle.as_u64().unwrap(), answer)
        };
        let mut handles = Vec::new();
        for play in [LATE_CATS, PASS, EXCHANGE] {
            let (whole, all) = answer(play, None, None);
            assert_eq!(all["stopped"], serde_json::Value::Null);
            assert!(all["count"].as_u64().unwrap() > 0);
            let (in_time, same) = answer(play, None, Some(1e9));
            assert_eq!(same, all);
            let (late, none) = answer(play, None, Some(0.0));
            assert_eq!(none["stopped"], "time");
            assert_eq!(
                (&none["count"], &none["leaves"]),
                (&0.into(), &serde_json::json!([]))
            );
            let (from_any, next) = answer(LATE_CATS, None, None);
            let (from_late, same) = answer(LATE_CATS, Some(late), None);
            assert_eq!(same, next);
            handles.extend([whole, in_time, late, from_any, from_late]);
        }
        for handle in handles {
            page().infer_free(handle as u32).unwrap();
        }
        assert_eq!(
            ask(PASS, None, Some(-1.0)),
            Err("ms: -1 is not a time to run".to_string())
        );
    }

    // a table read in steps, however short each, is the table read whole, and
    // refused as it is; one let go on the way loads nothing
    #[test]
    fn a_table_read_in_steps_is_the_table_read_whole() {
        use kwg::Node as _;
        let key = "tiny-in-steps";
        let nodes = |graph: &Kwg| {
            (graph.0.iter())
                .map(|node| {
                    let ends = (node.accepts(), node.is_end());
                    (node.tile(), ends, node.arc_index())
                })
                .collect::<Vec<_>>()
        };
        let table = |kind: &str| -> Result<_, String> {
            if kind.ends_with("wg") {
                let held = page().kwg(key)?;
                return Ok((nodes(&held.kwg), Vec::new(), held.max_tile));
            }
            let held = page()
                .klvs
                .read()
                .unwrap()
                .get(key)
                .cloned()
                .ok_or("none")?;
            let mut leaves = Vec::new();
            (held.klv)
                .for_each_tally_leave(27, |tally, value| leaves.push((tally.to_vec(), value)));
            assert_eq!(held.klv.max_tile(), held.max_tile);
            Ok((Vec::new(), leaves, held.max_tile))
        };
        let words = [&[A, T][..], &[C, A, T], &[S, E, A, T], &[T, E, A, S]].map(|word| word.into());
        let graph = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let leaves = klv::make_klv2(&[
            (&[A], 3.5),
            (&[A, E], -1.25),
            (&[E, E, S], 0.5),
            (&[S, T], 7.0),
        ]);
        for (kind, bytes) in [
            ("kwg", &graph[..]),
            ("kwg", kwg::EMPTY_KWG_BYTES),
            ("kbwg", kwg::EMPTY_KBWG_BYTES),
            ("klv", &leaves),
            ("kblv2", klv::EMPTY_KLV_BYTES),
        ] {
            for len in [bytes.len(), bytes.len() - 4, bytes.len() - 2, 2, 0] {
                let read = |at: usize, piece: &mut [u8]| {
                    piece.copy_from_slice(&bytes[at..at + piece.len()]);
                };
                let whole = match kind {
                    "kwg" => page().load_kwg::<kwg::Node22>(key.into(), len, read),
                    "kbwg" => page().load_kwg::<kwg::Node24>(key.into(), len, read),
                    "klv" => page().load_klv::<kwg::Node22>(key.into(), len, read),
                    _ => page().load_klv::<kwg::Node24>(key.into(), len, read),
                }
                .map(|()| table(kind).unwrap());
                page().evict_kwg(key).unwrap();
                page().evict_klv(key).unwrap();
                let step =
                    |handle| timed(|| page().precache_step(handle, (len, read), r#"{"ms":0}"#));
                let handle = (page().precache_new(kind, key.into(), len as u32)).unwrap();
                let other = page().precache_step(handle, (len + 1, read), r#"{"ms":0}"#);
                assert!(other.unwrap_err().ends_with(&format!("not {}", len + 1)));
                let mut walked = 0.0;
                let ended = loop {
                    match step(handle) {
                        Ok(answer) if report(&answer)["done"] == true => {
                            assert!(answer.ends_with(r#""answer":null}"#));
                            break Ok(table(kind).unwrap());
                        }
                        Ok(answer) => {
                            let now = report(&answer)["walked"].as_f64().unwrap();
                            assert!((walked..=1.0).contains(&now));
                            walked = now;
                            assert!(table(kind).is_err());
                        }
                        Err(err) => break Err(err),
                    }
                };
                assert_eq!(ended, whole, "{kind} {len}");
                assert_eq!(
                    step(handle).unwrap_err(),
                    format!("precache {handle} is done")
                );
                page().precache_free(handle).unwrap();
                assert_eq!(step(handle).unwrap_err(), no_load(handle));
            }
        }
        assert!(page().precache_new("kad", key.into(), 4).is_err());
        page().evict_klv(key).unwrap();
    }

    // infer_step to its end, however short each step, answers as infer does,
    // and its handle then serves as infer's; before that it is refused, and
    // one let go on the way leaves the next inference as it was
    #[test]
    fn infer_in_steps_ends_where_infer_does() {
        let _one = one_infer_test();
        let lexicon = "tiny-infer-steps";
        tiny_lexicon(lexicon);
        const EXCHANGE: &str = r#"{"action":"exchange","tiles":[1,1]}"#;
        let off = LATE_CATS.replace(r#""challenged_off":false"#, r#""challenged_off":true"#);
        let request = |play: &str, inferred: Option<u32>, list: usize| {
            infer_request(
                &serde_json::json!({
                    "rack": [S, E, A, T], "board": report(&infer_board()),
                    "lexicon": lexicon, "leave": "noleave", "rules": "CrosswordGame",
                    "play": report(play), "fuzz": infer::FUZZ, "list": list,
                    "weigh_passes": true, "inferred": inferred,
                })
                .to_string(),
            )
        };
        let infer = |play: &str, inferred: Option<u32>, list: usize| {
            let answer = page().infer(&request(play, inferred, list)).unwrap();
            let handle = report(&answer)["handle"].as_u64().unwrap() as u32;
            (handle, answer)
        };
        let step = |handle: u32| {
            let answer = timed(|| page().infer_step(handle, r#"{"ms":0,"count":null}"#));
            answer.map(|answer| (report(&answer), answer))
        };
        for play in [LATE_CATS, PASS, EXCHANGE, &off] {
            let (from, _) = infer(play, None, 0);
            for (inferred, list) in [(None, 3), (Some(from), 100_000)] {
                // one let go on the way
                let dropped = page().infer_new(&request(play, inferred, list)).unwrap();
                for _ in 0..9 {
                    assert_eq!(step(dropped).unwrap().0["done"], false);
                }
                page().infer_free(dropped).unwrap();
                assert_eq!(step(dropped).unwrap_err(), no_inference(dropped));

                let handle = page().infer_new(&request(play, inferred, list)).unwrap();
                let not_done = format!("inference {handle} is not done");
                let (mut steps, mut racks, mut total, mut walked) = (0, 0, None, 0.0);
                let last = loop {
                    let (told, answer) = step(handle).unwrap();
                    steps += 1;
                    let now = told["racks"].as_u64().unwrap();
                    assert!(now >= racks);
                    racks = now;
                    let listed = told["walked"].as_f64().unwrap();
                    assert!((walked..=1.0).contains(&listed) && (racks == 0 || listed == 1.0));
                    walked = listed;
                    let all = told["racks_total"].as_u64().unwrap();
                    assert_eq!(*total.get_or_insert(all), all);
                    if told["done"] == true {
                        break answer;
                    }
                    assert!(told.get("answer").is_none());
                    let of = r#"{"tiles":[1,5],"unseen":null,"rack":null}"#;
                    assert_eq!(page().infer_pair(handle, of).unwrap_err(), not_done);
                    assert_eq!(page().infer_export(handle).unwrap_err(), not_done);
                    assert_eq!(page().infer_part(handle, 0, 1).unwrap_err(), not_done);
                    assert_eq!(
                        page().infer_new(&request(play, Some(handle), 0)),
                        Err(format!("inferred: {not_done}"))
                    );
                };
                assert!(steps > 9);
                assert!(racks > 0 && Some(racks) == total);
                assert_eq!(
                    step(handle).unwrap_err(),
                    format!("inference {handle} is done")
                );
                let (whole, answer) = infer(play, inferred, list);
                assert_eq!(
                    last,
                    format!(
                        r#"{{"done":true,"walked":1.0,"racks":{racks},"racks_total":{racks},"answer":{}}}"#,
                        answer.replacen(
                            &format!(r#"{{"handle":{whole},"#),
                            &format!(r#"{{"handle":{handle},"#),
                            1
                        )
                    )
                );
                assert_eq!(page().infer_export(handle), page().infer_export(whole));
                // what is asked of it, in steps as in one go
                let bytes = page().infer_export(handle).unwrap();
                for count in [1000, 7, u32::MAX] {
                    let mut parts = Vec::new();
                    loop {
                        let from = parts.len() as u32;
                        let part = page().infer_export_part(handle, from, count).unwrap();
                        if part.is_empty() {
                            break;
                        }
                        parts.extend(part);
                    }
                    assert!(parts == bytes);
                }
                let to_end = |step: &dyn Fn() -> Result<String, String>| {
                    let mut walked = 0.0;
                    loop {
                        let answer = timed(step).unwrap();
                        let told = report(&answer);
                        let now = told["walked"].as_f64().unwrap();
                        assert!((walked..=1.0).contains(&now));
                        walked = now;
                        if told["done"] == true {
                            let answer =
                                answer.strip_prefix(r#"{"done":true,"walked":1.0,"answer":"#);
                            break answer.unwrap().strip_suffix('}').unwrap().to_owned();
                        }
                    }
                };
                const NOW: &str = r#"{"ms":0}"#;
                for of in [
                    r#"{"tiles":[1,5],"unseen":null,"rack":null}"#,
                    r#"{"tiles":[1,1],"unseen":null,"rack":null}"#,
                ] {
                    let job = page().infer_pair_new(handle, of).unwrap();
                    let answer = to_end(&|| page().infer_pair_step(job, NOW));
                    assert_eq!(answer, page().infer_pair(handle, of).unwrap());
                    page().infer_pair_free(job).unwrap();
                }
                for of in [
                    r#"{"tiles":[5,1],"unseen":null}"#,
                    r#"{"tiles":[],"unseen":null}"#,
                    r#"{"tiles":[26,26,26],"unseen":null}"#,
                ] {
                    let job = page().infer_leave_new(handle, of).unwrap();
                    let answer = to_end(&|| page().infer_leave_step(job, NOW));
                    assert_eq!(answer, page().infer_leave(handle, of).unwrap());
                    page().infer_leave_free(job).unwrap();
                }
                let (first, more) = bytes.split_at(bytes.len() / 3);
                let job = page().infer_import_new(first.to_vec()).unwrap();
                page().infer_import_add(job, more).unwrap();
                let again = to_end(&|| page().infer_import_step(job, NOW));
                let again = again.parse::<u32>().unwrap();
                assert!(page().infer_export(again).unwrap() == bytes);
                assert!(page().infer_import_add(job, more).is_err());
                page().infer_import_free(job).unwrap();
                page().infer_free(again).unwrap();
                let job = page().infer_import_new(first.to_vec()).unwrap();
                assert_eq!(
                    page().infer_import_step(job, NOW),
                    page().infer_import(first).map(|handle| handle.to_string())
                );
                page().infer_import_free(job).unwrap();
                let short = page().infer_new(&request(play, inferred, list)).unwrap();
                let told = page()
                    .infer_step(short, r#"{"ms":null,"count":2}"#)
                    .unwrap();
                let listed = report(&last)["answer"]["leaves"].clone();
                let first = &listed.as_array().unwrap()[..2];
                assert_eq!(report(&told)["answer"]["leaves"], serde_json::json!(first));
                for handle in [handle, whole, short] {
                    let part = |from, count| page().infer_part(handle, from, count).unwrap();
                    for each in [1, 7, u32::MAX] {
                        let all = in_parts(each, part);
                        assert!(
                            last.contains(&format!(r#""leaves":{all},"tiles""#)),
                            "{each}"
                        );
                    }
                }
                page().infer_free(short).unwrap();
                let (from_steps, next) = infer(LATE_CATS, Some(handle), 9);
                let (from_whole, same) = infer(LATE_CATS, Some(whole), 9);
                assert_eq!(but_handle(&next), but_handle(&same));
                for handle in [handle, whole, from_steps, from_whole] {
                    page().infer_free(handle).unwrap();
                }
            }
            page().infer_free(from).unwrap();
        }
        // a move that tells nothing is done at the first step, of no racks
        let nothing = (page().infer_new(&infer_request(
            &serde_json::json!({
                "rack": [S, E, A, T], "board": report(&infer_board()), "lexicon": lexicon,
                "leave": "noleave", "rules": "CrosswordGame", "play": report(PASS),
                "fuzz": infer::FUZZ,
            })
            .to_string(),
        )))
        .unwrap();
        let told = report(
            &page()
                .infer_step(nothing, r#"{"ms":null,"count":null}"#)
                .unwrap(),
        );
        assert_eq!(
            (
                &told["done"],
                &told["racks_total"],
                &told["answer"]["count"]
            ),
            (&true.into(), &0.into(), &0.into())
        );
        page().infer_free(nothing).unwrap();
    }

    // a list read each many at a time by part(from, count), put together
    fn in_parts(each: u32, part: impl Fn(u32, u32) -> String) -> String {
        let (mut all, mut from) = (Vec::new(), 0u32);
        loop {
            let some = part(from, each);
            if some == "[]" {
                break;
            }
            all.push(some[1..some.len() - 1].to_string());
            assert!(all.len() < 1_000_000, "no end");
            from = from.saturating_add(each);
        }
        assert_eq!(part(u32::MAX, u32::MAX), "[]");
        format!("[{}]", all.join(","))
    }

    // an answer of infer's after its handle
    fn but_handle(answer: &str) -> &str {
        &answer[answer.find(',').unwrap()..]
    }

    // a sim given an inference's handle deals its opponent one of its leaves
    // each iteration, as one given the same leaves as a list does, and keeps
    // them once the handle is freed; sim_set takes a handle too. The handle
    // goes with neither known tiles nor kept leaves, and its leaves must fit
    // what the sim's opponent may hold
    #[test]
    fn a_sim_deals_its_opponent_one_of_an_inferences_leaves() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-sim");
        let inferred = || {
            let answer = report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-sim","leave":"noleave","rules":"CrosswordGame","play":{CATS},"fuzz":{}}}"#,
                    cat_board(),
                    infer::FUZZ
                )))
                .unwrap(),
            );
            assert!(answer["count"].as_u64().unwrap() > 0);
            answer["handle"].as_u64().unwrap() as u32
        };
        let handle = inferred();
        let leaves = page().inference_of(handle).unwrap().made.leaves.clone();
        let from_handle = sim_of(
            "tiny-infer-sim",
            &cat_board(),
            &format!(r#","inferred":{handle}"#),
        );
        page().infer_free(handle).unwrap();
        // the sim and this test share the leaves; none were copied
        assert_eq!(std::sync::Arc::strong_count(&leaves), 2);
        let listed = (0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect::<Vec<_>>();
        let kept = (listed.iter())
            .map(|(tiles, weight)| serde_json::json!({"tiles": tiles, "weight": weight}))
            .collect::<Vec<_>>();
        let from_list = sim_of(
            "tiny-infer-sim",
            &cat_board(),
            &format!(r#","kept":{}"#, serde_json::Value::Array(kept)),
        );
        let none = sim_of("tiny-infer-sim", &cat_board(), "");
        let racks = rolled(from_handle, 20);
        assert_eq!(rolled(from_list, 20), racks);
        assert_ne!(rolled(none, 20), racks);
        page().sim_free(none).unwrap();
        // sim_set takes a handle: a sim with none then deals as one made with
        // it
        let again = inferred();
        let set = sim_of("tiny-infer-sim", &cat_board(), "");
        page()
            .sim_set(set, &format!(r#"{{"inferred":{again}}}"#))
            .unwrap();
        assert_eq!(rolled(set, 20), racks);
        for sim in [from_handle, from_list, set] {
            page().sim_free(sim).unwrap();
        }

        let err = page()
            .sim_set(from_handle, &format!(r#"{{"inferred":{again}}}"#))
            .unwrap_err();
        assert!(err.starts_with("sim "), "{err}");
        let both = page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-sim","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"known":[{E}],"inferred":{again}}}"#,
            cat_board()
        )))
        .unwrap();
        page().sim_free(both).unwrap();
        for (more, said) in [
            (format!(r#","inferred":{handle}"#), "inferred: inference "),
            (
                format!(r#","kept":[{{"tiles":[0],"weight":1}}],"inferred":{again}"#),
                "kept, inferred",
            ),
        ] {
            let err = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-sim","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4{more}}}"#,
                cat_board()
            )))
            .unwrap_err();
            assert!(err.starts_with(said), "{err}");
        }
        // a mover holding both blanks leaves the opponent none to keep
        let err = page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[0,0,{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-sim","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"inferred":{again}}}"#,
            cat_board()
        )))
        .unwrap_err();
        assert!(err.contains("is not all among the tiles unseen"), "{err}");
        page().infer_free(again).unwrap();
    }

    // an exchange's inference holds the racks its mover may hold now, each
    // whole (the draw came before the tiles thrown back went in): a sim given
    // its handle deals the opponent one of them each iteration, nothing dealt
    // from the tiles unseen; infer's tiles are those racks' chances; exported
    // and imported they deal the same, and bytes that do not add up are
    // refused; with a known tile, only racks holding it are dealt; threats
    // weigh each of them whole
    #[test]
    fn an_exchanges_inference_deals_its_mover_whole_racks() {
        const B: u8 = 2;
        const D: u8 = 4;
        const F: u8 = 6;
        const G: u8 = 7;
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-exchange");
        let rack = [S, E, A, T];
        let others = [B, B, D, D, D, F, F, G, G, G, E, E, S, S, T, T];
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        let board = late_board(&racks);
        let exchange = r#"{"action":"exchange","tiles":[0,0,0]}"#;
        let answer = report(
            &page().infer(&infer_request(&format!(
                r#"{{"rack":{rack:?},"board":{board},"lexicon":"tiny-infer-exchange","leave":"noleave","rules":"CrosswordGame","play":{exchange},"fuzz":{}}}"#,
                infer::FUZZ
            )))
            .unwrap(),
        );
        let handle = answer["handle"].as_u64().unwrap() as u32;
        let inferred = page().inference_of(handle).unwrap();
        let whole = inferred.made.racks.clone().unwrap();
        let tiles_of = |counts: &[u8]| {
            (0u8..)
                .zip(counts)
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                .collect::<Vec<_>>()
        };
        let mut held_racks = std::collections::HashSet::new();
        let mut held = vec![0.0; whole.num_letters()];
        let mut total = 0.0;
        whole.each_rack(|_, counts, weight| {
            held_racks.insert(tiles_of(counts));
            total += weight;
            for (held, &count) in held.iter_mut().zip(counts) {
                if count > 0 {
                    *held += weight;
                }
            }
        });
        assert!(held_racks.len() > 1);
        for (tile, held) in held.iter().enumerate() {
            assert_near(&answer["tiles"][tile]["held"], held / total);
        }
        let sim_with = |more: &str| {
            page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":{rack:?},"board":{board},"lexicon":"tiny-infer-exchange","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"seed":7,"plies":2{more}}}"#
            )))
            .unwrap()
        };
        let from_handle = sim_with(&format!(r#","inferred":{handle}"#));
        let racks_dealt = rolled(from_handle, 40);
        let none = sim_with("");
        assert_ne!(rolled(none, 40), racks_dealt);
        page().sim_free(none).unwrap();
        // exported and imported: the same racks, the same deal
        let bytes = page().infer_export(handle).unwrap();
        let again = page().infer_import(&bytes).unwrap();
        let imported = page()
            .inference_of(again)
            .unwrap()
            .made
            .racks
            .clone()
            .unwrap();
        assert_eq!(
            imported
                .weights()
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            whole
                .weights()
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(imported.pool(), whole.pool());
        let from_import = sim_with(&format!(r#","inferred":{again}"#));
        assert_eq!(rolled(from_import, 40), racks_dealt);
        let mut cut = bytes.clone();
        cut.pop();
        let tagged = (bytes.len() - whole.weights().len() * 8 - 7 - whole.pool().len())..;
        let mut other_tag = bytes.clone();
        other_tag[tagged.start] = 2;
        for bad in [cut, other_tag] {
            let err = page().infer_import(&bad).unwrap_err();
            assert!(err.contains("do not add up"), "{err}");
        }
        // a known tile: only the racks holding it are dealt
        let known = sim_with(&format!(r#","known":[{B}],"inferred":{handle}"#));
        assert_ne!(rolled(known, 40), racks_dealt);
        // threats weigh each rack whole: as many racks as the inference holds
        let threats = serde_json::from_str::<serde_json::Value>(
            &page().threats(&threats_request(&format!(
                    r#"{{"rack":{rack:?},"board":{board},"lexicon":"tiny-infer-exchange","rules":"CrosswordGame","inferred":{handle}}}"#
                )))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(threats["racks"], held_racks.len());
        for sim in [from_handle, from_import, known] {
            page().sim_free(sim).unwrap();
        }
        page().infer_free(handle).unwrap();
        page().infer_free(again).unwrap();
    }

    // a sim given kept leaves deals its opponent one of them each iteration,
    // chosen by weight, as sim_set does too; known and kept do not go together
    #[test]
    fn a_sim_deals_its_opponent_one_of_its_kept_leaves() {
        let kept =
            format!(r#""kept":[{{"tiles":[{E},{E}],"weight":3}},{{"tiles":[0],"weight":1}}]"#);
        let handle = sim_of("tiny-sim-kept", &cat_board(), &format!(",{kept}"));
        let none = sim_of("tiny-sim-kept", &cat_board(), "");
        assert_ne!(rolled(handle, 40), rolled(none, 40));
        page().sim_free(none).unwrap();
        // sim_set to the blank alone, the E's weighing nothing
        page()
            .sim_set(
                handle,
                &format!(
                    r#"{{"kept":[{{"tiles":[{E},{E}],"weight":0}},{{"tiles":[0],"weight":1}}]}}"#
                ),
            )
            .unwrap();
        let blank = sim_of("tiny-sim-kept", &cat_board(), r#","known":[0]"#);
        rolled(blank, 40);
        assert_eq!(rolled(handle, 20), rolled(blank, 20));
        page().sim_free(blank).unwrap();
        page().sim_free(handle).unwrap();

        tiny_lexicon("tiny-sim-kept-bad");
        for (more, said) in [
            (
                String::from(r#","kept":[{"tiles":[0],"weight":-1}]"#),
                "kept[0]: weight",
            ),
            (
                r#","kept":[{"tiles":[0,0,0],"weight":1}]"#.into(),
                "kept[0]: ",
            ),
            (
                r#","kept":[{"tiles":[0],"weight":0}]"#.into(),
                "kept: weights",
            ),
            (
                r#","kept":[{"tiles":[0],"weight":1e308},{"tiles":[0],"weight":1e308}]"#.into(),
                "kept: weights",
            ),
        ] {
            let err = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-kept-bad","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4{more}}}"#,
                cat_board()
            )))
            .unwrap_err();
            assert!(err.starts_with(said), "{err}");
        }
    }

    #[test]
    fn a_sim_steps_until_its_time_is_up() {
        let sim = cat_sim("tiny-sim-clock");
        // the clock reads 0, 1, 2, ... a call: the deadline is 0 + 6.5, and
        // the reads before iterations and their second rollouts read 1 to 6,
        // then 7
        let answer = report(
            &timed(|| page().sim_step(sim, &sim_step_request(r#"{"ms":6.5,"prune":false}"#)))
                .unwrap(),
        );
        assert_eq!(answer["stepped"], 3);
        // iterations bound it too, whichever ends first
        let answer = report(
            &timed(|| {
                page().sim_step(
                    sim,
                    &sim_step_request(r#"{"ms":1000,"iterations":2,"prune":false}"#),
                )
            })
            .unwrap(),
        );
        assert_eq!(answer["stepped"], 2);
        assert!(
            timed(|| page().sim_step(sim, &sim_step_request(r#"{"ms":-1,"prune":false}"#)))
                .is_err()
        );
        page().sim_free(sim).unwrap();
    }

    // scores are points: a thousand of them ahead wins, behind loses; and a
    // sim must be told them
    #[test]
    fn a_sims_scores_are_points() {
        tiny_lexicon("tiny-sim-scores");
        let sim_new = |scores: &str| {
            page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-scores","leave":"noleave","rules":"CrosswordGame","turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"seed":7{scores}}}"#,
                cat_board()
            )))
        };
        for (scores, ahead) in [
            (r#","scores":[1000,0]"#, true),
            (r#","scores":[0,1000]"#, false),
        ] {
            let sim = sim_new(scores).unwrap();
            sim_add(sim, &format!("[{PASS}]")).unwrap();
            let answer = step(sim, r#"{"iterations":4,"prune":false}"#);
            let win = answer["candidates"][0]["win"]["mean"].as_f64().unwrap();
            assert!(
                if ahead { win > 0.999 } else { win < 0.001 },
                "{scores}: {win}"
            );
            page().sim_free(sim).unwrap();
        }
        // past what millipoints can hold: refused
        assert!(sim_new(r#","scores":[2147484,0]"#).is_err());
        // the plies may be null but not left out
        let req = |plies: &str| {
            sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-scores","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{plies}}}"#,
                cat_board()
            ))
        };
        let err = page().sim_new(&req("")).unwrap_err();
        assert!(err.contains("missing field `plies`"), "{err}");
        page()
            .sim_free(page().sim_new(&req(r#","plies":null"#)).unwrap())
            .unwrap();
    }

    // stitched_z is wolges's at whole iterations from 1 and an alpha between 0
    // and 1, and refuses anything else
    #[test]
    fn stitched_z_is_wolges_own_within_its_bounds() {
        for (iterations, alpha) in [(1.0, 0.05), (1000.0, 0.05), (87057.0, 0.01), (1e15, 0.5)] {
            assert_eq!(
                stitched_z(iterations, alpha).unwrap(),
                move_picker::stitched_z(iterations as u64, alpha)
            );
        }
        for (iterations, alpha) in [
            (0.0, 0.05),
            (1.5, 0.05),
            (f64::NAN, 0.05),
            (f64::INFINITY, 0.05),
            (u64::MAX as f64, 0.05),
            (16.0, 0.0),
            (16.0, 1.0),
            (16.0, -0.5),
            (16.0, f64::NAN),
        ] {
            assert!(
                stitched_z(iterations, alpha).is_err(),
                "{iterations} {alpha}"
            );
        }
    }

    // a sim's spread and leaves are its equity's two parts: on every rollout
    // they sum to it, so their means do too, a lead at the start counted in
    // neither; with a table that values leaves, its leaves are not all 0
    #[test]
    fn a_sims_spread_and_leaves_sum_to_its_equity() {
        tiny_lexicon("tiny-sim-parts");
        // a leave table of one tile each, in the graph's sorted order
        let leaves: [(&[u8], f32); 5] = [
            (&[A], 1.5),
            (&[C], -2.0),
            (&[E], 3.25),
            (&[S], 8.0),
            (&[T], 0.75),
        ];
        let words = leaves
            .iter()
            .map(|&(tiles, _)| tiles.into())
            .collect::<Vec<bites::Bites>>();
        let graph = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((graph.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&graph);
        bytes.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
        for &(_, value) in &leaves {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let table = Klv::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
            piece.copy_from_slice(&bytes[at..at + piece.len()])
        })
        .unwrap();
        cache_klv(
            "tiny-sim-parts-leaves".into(),
            CachedKlv::new(table).unwrap(),
        )
        .unwrap();
        let sim = page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-parts","leave":"tiny-sim-parts-leaves","rules":"CrosswordGame","scores":[100,40],"turn":0,"zero_turns":0,"pass_turns":0,"plies":2,"seed":7}}"#,
            cat_board()
        )))
        .unwrap();
        sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":32,"prune":false}"#);
        let candidates = answer["candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 2);
        let mut valued = 0;
        for candidate in candidates {
            let mean = |field: &str| candidate[field]["mean"].as_f64().unwrap();
            let (equity, spread, leaves) = (mean("equity"), mean("spread"), mean("leaves"));
            assert!(
                (spread + leaves - equity).abs() < 1e-9,
                "{spread} + {leaves} against {equity}"
            );
            valued += (leaves != 0.0) as usize;
        }
        assert!(valued > 0, "every candidate's leaves 0");
        page().sim_free(sim).unwrap();
    }

    // a sim knows the passes in a row so far: under German rules, where four
    // passes in a row end the game, after three a pass ends it at once, and no
    // ply follows
    #[test]
    fn a_sims_passes_so_far_can_end_its_game() {
        tiny_lexicon("tiny-sim-passes");
        let plies_reached = |pass_turns: u16| {
            let sim = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-passes","leave":"noleave","rules":"CrosswordGame/german","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":{pass_turns},"plies":4,"seed":7}}"#,
                cat_board()
            )))
            .unwrap();
            sim_add(sim, &format!("[{PASS}]")).unwrap();
            let answer = step(sim, r#"{"iterations":4,"prune":false}"#);
            page().sim_free(sim).unwrap();
            answer["candidates"][0]["plies"][0]["n"].as_u64().unwrap()
        };
        assert_eq!(plies_reached(0), 4);
        assert_eq!(plies_reached(3), 0);
    }

    // near the end the others are dealt what is left: here the two blanks, the
    // board holding every other tile but the rack
    #[test]
    fn a_sims_others_hold_what_is_left_by_default() {
        tiny_lexicon("tiny-sim-late");
        let Tables { game_config, .. } = page()
            .tables("tiny-sim-late", "noleave", "CrosswordGame")
            .unwrap();
        let alphabet = game_config.alphabet();
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for tile in [S, E, A, T] {
            left[tile as usize] -= 1;
        }
        let mut board = vec![vec![0i8; 15]; 15];
        let mut squares = board.iter_mut().flatten();
        for (tile, &count) in left.iter().enumerate().skip(1) {
            for _ in 0..count {
                *squares.next().unwrap() = tile as i8;
            }
        }
        let sim = sim_of("tiny-sim-late", &serde_json::to_string(&board).unwrap(), "");
        sim_add(sim, &format!("[{PASS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":2,"prune":false}"#);
        assert_eq!(answer["stepped"], 2);
        page().sim_free(sim).unwrap();
    }

    #[test]
    fn a_sim_with_a_full_bag_rolls_out_on_the_whole_lexicon() {
        let sim = sim_of("tiny-sim-whole", &cat_board(), "");
        let Tables { kwg, .. } = page()
            .tables("tiny-sim-whole", "noleave", "CrosswordGame")
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(
            &page().sims.lock().unwrap().live[&sim].kwg,
            &kwg
        ));
        page().sim_free(sim).unwrap();
    }

    // the graph a sim of the board holds once it has started
    // an endgame's graph made as its first steps make it, with no limit
    fn make_graph(handle: u32) {
        let mut endgames = page().endgames.lock().unwrap();
        let made = endgames.live.get_mut(&handle).unwrap().start_on(None);
        drop(endgames);
        assert_eq!(made, Ok(true));
    }

    // the lexicon's graph pruned for the board at once
    fn pruned_kwg(
        game_config: &std::sync::Arc<CachedRules<Words>>,
        board_tiles: &[u8],
        kwg: &std::sync::Arc<CachedKwg>,
    ) -> Result<Kwg, String> {
        let tables = (game_config.clone(), kwg.clone());
        let mut job = PruneJob::new(tables, board_tiles, None, Vec::new())?;
        job.prune_on(None)?;
        Ok(job.graph()?.unwrap())
    }

    fn late_kwg(lexicon: &str, board_tiles: &[u8]) -> std::sync::Arc<CachedKwg> {
        let rules = "CrosswordGame";
        if let Some(held) = page().held_late_kwg(lexicon, rules, board_tiles).unwrap() {
            return held;
        }
        let Tables {
            game_config, kwg, ..
        } = page().tables(lexicon, "noleave", rules).unwrap();
        let mut job = PruneJob::new((game_config, kwg), board_tiles, None, Vec::new()).unwrap();
        job.prune_on(None).unwrap();
        let graph = std::sync::Arc::new(CachedKwg::new(job.graph().unwrap().unwrap()));
        page()
            .hold_late_kwg(lexicon.into(), rules.into(), board_tiles, &graph)
            .unwrap();
        graph
    }

    #[test]
    fn a_graph_pruned_in_kept_nodes_is_the_graph_pruned_anew() {
        tiny_lexicon("tiny-pruned-again");
        let Tables {
            game_config, kwg, ..
        } = page()
            .tables("tiny-pruned-again", "noleave", "CrosswordGame")
            .unwrap();
        let fields = |graph: &Kwg| {
            (graph.0.iter())
                .map(|node| {
                    use kwg::Node;
                    (node.tile(), node.accepts(), node.is_end(), node.arc_index())
                })
                .collect::<Vec<_>>()
        };
        // each graph pruned with nothing kept
        let anew = |board_tiles: &[u8]| {
            let mut words = Vec::<bites::Bites>::new();
            movegen::KurniaMoveGenerator::<u32, false, false>::try_new(&game_config)
                .unwrap()
                .gen_remaining_words(
                    &movegen::BoardSnapshot::new(
                        board_tiles,
                        &game_config,
                        &movegen::Vocab::bare(&kwg.kwg),
                        &Klv::empty().unwrap(),
                    ),
                    |word: &[u8]| words.push(word.into()),
                )
                .unwrap();
            fields(
                &Kwg::from_bytes_alloc(&build::build_for_game(&game_config, &words).unwrap())
                    .unwrap(),
            )
        };
        let dim = game_config.board_layout().dim();
        let board_with = |row: usize, word: &[u8]| {
            let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
            let at = row * dim.cols as usize + 5;
            board_tiles[at..at + word.len()].copy_from_slice(word);
            board_tiles
        };
        let boards = [
            board_with(7, &[C, A, T]),
            board_with(3, &[A, T]),
            vec![0u8; dim.rows as usize * dim.cols as usize],
            board_with(7, &[C, A, T, S]),
        ];
        // late graphs, each in place of the one held, on boards that do not
        // only add tiles to the board before
        page().forget_late_kwg("tiny-pruned-again").unwrap();
        for board_tiles in &boards {
            let late = late_kwg("tiny-pruned-again", board_tiles);
            assert!(fields(&late.kwg) == anew(board_tiles));
        }
        page().forget_late_kwg("tiny-pruned-again").unwrap();
        // graphs pruned one after another
        for board_tiles in &boards {
            let graph = pruned_kwg(&game_config, board_tiles, &kwg).unwrap();
            assert!(fields(&graph) == anew(board_tiles));
        }
    }

    // a sim stepped with no time at all makes its graph, and the one of the
    // words its opponent knows, a part a step before it rolls out, and answers
    // as one stepped at once; build_kbwg in steps gives build_kbwg's bytes
    #[test]
    fn a_sims_graphs_are_made_in_its_first_steps() {
        let lexicon = "tiny-sim-starts";
        tiny_lexicon(lexicon);
        let Tables { game_config, .. } =
            page().tables(lexicon, "noleave", "CrosswordGame").unwrap();
        let board = serde_json::to_string(&all_but_seat_board(&game_config)).unwrap();
        for more in ["", r#","opponent_unknown":[[1,20]]"#] {
            let begun = || {
                page().forget_late_kwg(lexicon).unwrap();
                let sim = sim_of(lexicon, &board, more);
                sim_add(sim, &format!("[{PASS}]")).unwrap();
                sim
            };
            let whole = begun();
            let want = step(whole, r#"{"iterations":8,"prune":false}"#);
            let sim = begun();
            let mut steps = 0;
            loop {
                let answer = step(sim, r#"{"iterations":8,"ms":0,"prune":false}"#);
                assert_eq!(answer["stepped"], 0);
                let starting = page().sims.lock().unwrap().live[&sim].start.is_some();
                if !starting {
                    break;
                }
                assert_eq!(answer["stopped"], "time");
                steps += 1;
            }
            assert!(steps > 5, "{steps}");
            assert_eq!(step(sim, r#"{"iterations":8,"prune":false}"#), want);
            for sim in [whole, sim] {
                page().sim_free(sim).unwrap();
            }
        }
        page().forget_late_kwg(lexicon).unwrap();
        let request = format!(
            r#"{{"lexicon":"{lexicon}","rules":"CrosswordGame","board":{board},"max_memory_mb":null}}"#
        );
        let job = page().build_kbwg_new(&request).unwrap();
        let built = loop {
            let answer = report(&page().build_kbwg_step(job, r#"{"ms":0}"#).unwrap());
            if answer["done"] == true {
                break answer["answer"].as_u64().unwrap() as u32;
            }
            assert!(answer["walked"].as_f64().unwrap() < 1.0, "{answer}");
        };
        page().build_kbwg_free(job).unwrap();
        assert_eq!(
            page().build_kbwg_take(built).unwrap(),
            page().build_kbwg(&request).unwrap()
        );
        assert!(page().build_kbwg_take(built).is_err());
    }

    // a late sim under a cap it never reaches steps as one with none; under
    // one smaller than the page holds (1 MiB) its late graph is the lexicon's
    // own and a step stops at once, out of memory; a cap of 0 is refused
    #[test]
    fn a_sim_under_a_cap_steps_as_one_without_or_is_out_of_memory() {
        let lexicon = "tiny-sim-capped";
        tiny_lexicon(lexicon);
        let Tables { game_config, .. } =
            page().tables(lexicon, "noleave", "CrosswordGame").unwrap();
        let board = serde_json::to_string(&all_but_seat_board(&game_config)).unwrap();
        let answer = |more: &str| {
            let sim = sim_of(lexicon, &board, more);
            sim_add(sim, &format!("[{PASS}]")).unwrap();
            let answer = step(sim, r#"{"iterations":8,"prune":false}"#);
            page().sim_free(sim).unwrap();
            answer
        };
        let free = answer("");
        assert_eq!(answer(r#","max_memory_mb":4096"#), free);
        // more held than the cap
        let tight = holding(2 << 20, 0, || answer(r#","max_memory_mb":1"#));
        assert_eq!(tight["out_of_memory"], true, "{tight}");
        assert_eq!(tight["stepped"], 0, "{tight}");
        let none = answer(r#","max_memory_mb":0"#);
        assert_eq!(none["out_of_memory"], true, "{none}");
        assert_eq!(none["stepped"], 0, "{none}");
    }

    #[test]
    fn a_sim_rolls_out_on_the_words_its_board_can_still_take() {
        tiny_lexicon("tiny-sim-pruned");
        let Tables {
            game_config, kwg, ..
        } = page()
            .tables("tiny-sim-pruned", "noleave", "CrosswordGame")
            .unwrap();
        let board = all_but_seat_board(&game_config);
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare(&game_config, &[S, E, A, T], &board)
            .unwrap();
        let board_tiles = &kibitzer.board_tiles;
        let mut remaining = Vec::<bites::Bites>::new();
        movegen::KurniaMoveGenerator::<u32, false, false>::try_new(&game_config)
            .unwrap()
            .gen_remaining_words(
                &movegen::BoardSnapshot::new(
                    board_tiles,
                    &game_config,
                    &movegen::Vocab::bare(&kwg.kwg),
                    &Klv::empty().unwrap(),
                ),
                |word: &[u8]| remaining.push(word.into()),
            )
            .unwrap();
        let has_word = |graph: &Kwg, word: &[u8]| {
            let mut p = 0;
            for &tile in word {
                p = graph.seek(p, tile);
                if p < 0 {
                    return false;
                }
            }
            graph.node(p).is_ok_and(kwg::Node::accepts)
        };
        let sim = sim_of(
            "tiny-sim-pruned",
            &serde_json::to_string(&board).unwrap(),
            "",
        );
        sim_add(sim, &format!("[{PASS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":2,"prune":false}"#);
        assert_eq!(answer["stepped"], 2);
        assert_eq!(answer["candidates"].as_array().unwrap().len(), 1);
        let sims = page().sims.lock().unwrap();
        let graph = &sims.live[&sim].kwg.kwg;
        let words = [
            &[A, T][..],
            &[C, A, T],
            &[C, A, T, S],
            &[E, A, T],
            &[S, E, A, T],
            &[S, E, T],
        ];
        for word in words {
            assert!(has_word(&kwg.kwg, word));
            assert_eq!(
                has_word(graph, word),
                remaining.iter().any(|w| w[..] == *word),
                "{word:?}"
            );
        }
        assert!(words.iter().any(|&word| !has_word(graph, word)));
        drop(sims);
        page().sim_free(sim).unwrap();
    }

    // every tile but SEAT's laid square by square from the top left, C first
    // and the blanks as A, so that a sim's bag is empty and its graph pruned
    fn all_but_seat_board(game_config: &game_config::GameConfig) -> Vec<Vec<i8>> {
        let alphabet = game_config.alphabet();
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for tile in [S, E, A, T] {
            left[tile as usize] -= 1;
        }
        let mut board = vec![vec![0i8; 15]; 15];
        let mut squares = board.iter_mut().flatten();
        let tiles = std::iter::once(C).chain((1..alphabet.len()).filter(|&tile| tile != C));
        for tile in tiles {
            for _ in 0..left[tile as usize] {
                *squares.next().unwrap() = tile as i8;
            }
        }
        for _ in 0..left[0] {
            *squares.next().unwrap() = -(A as i8);
        }
        board
    }

    // a sim's late graph is held for the very board it was pruned for, and a
    // board with tiles added since is pruned for anew from the lexicon's own:
    // the tiles added may be a phony left standing, beside which a valid move
    // makes a word the graph held dropped
    #[test]
    fn a_sim_on_a_board_with_tiles_added_prunes_its_graph_anew() {
        const D: u8 = 4;
        const O: u8 = 15;
        const Q: u8 = 17;
        let mut words = [&[C, A, T][..], &[C, O, D]]
            .iter()
            .map(|&word| word.into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let graph = Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
            piece.copy_from_slice(&bytes[at..at + piece.len()])
        })
        .unwrap();
        page()
            .kwgs
            .write()
            .unwrap()
            .insert("tiny-sim-added".into(), CachedKwg::new(graph).into());
        let Tables {
            game_config, kwg, ..
        } = page()
            .tables("tiny-sim-added", "noleave", "CrosswordGame")
            .unwrap();
        let fields = |graph: &Kwg| {
            (graph.0.iter())
                .map(|node| {
                    use kwg::Node;
                    (node.tile(), node.accepts(), node.is_end(), node.arc_index())
                })
                .collect::<Vec<_>>()
        };
        let anew =
            |board_tiles: &[u8]| fields(&pruned_kwg(&game_config, board_tiles, &kwg).unwrap());
        // CAT across row 7 from column 5 and a Q under its A, the other C and
        // both blanks far off; then an O under its C, a phony (OQ no word),
        // beside which D makes COD down, a word the board before could not
        // take
        let cols = game_config.board_layout().dim().cols as usize;
        let mut fewer = vec![0u8; game_config.board_layout().dim().rows as usize * cols];
        for (at, tile) in [
            (7 * cols + 5, C),
            (7 * cols + 6, A),
            (7 * cols + 7, T),
            (8 * cols + 6, Q),
            (14 * cols, C),
            (14 * cols + 2, 0x81),
            (14 * cols + 4, 0x81),
        ] {
            fewer[at] = tile;
        }
        let mut more = fewer.clone();
        more[8 * cols + 5] = O;
        assert!(anew(&fewer) != anew(&more));
        let late = |board_tiles: &[u8]| late_kwg("tiny-sim-added", board_tiles);
        page().forget_late_kwg("tiny-sim-added").unwrap();
        let first = late(&fewer);
        let again = late(&fewer);
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        drop((first, again));
        let added = late(&more);
        assert!(fields(&added.kwg) == anew(&more));
        page().forget_late_kwg("tiny-sim-added").unwrap();
    }

    // the tiles known to be on the opponent's rack are on it every iteration
    #[test]
    fn a_sims_known_tiles_are_on_the_opponents_rack() {
        let handle = sim_of(
            "tiny-sim-known",
            &cat_board(),
            &format!(r#","known":[{E},{E},0]"#),
        );
        let held = sim_of(
            "tiny-sim-known",
            &cat_board(),
            &format!(r#","kept":[{{"tiles":[{E},{E},0],"weight":1}}]"#),
        );
        let none = sim_of("tiny-sim-known", &cat_board(), "");
        let known = rolled(handle, 20);
        assert_eq!(rolled(held, 20), known);
        assert_ne!(rolled(none, 20), known);
        page().sim_free(held).unwrap();
        page().sim_free(none).unwrap();
        page().sim_free(handle).unwrap();
        // more than the opponent holds, or more than are unseen: refused
        tiny_lexicon("tiny-sim-known-bad");
        for known in ["[5,5,5,5,5,5,5,5]", "[0,0,0]"] {
            let err = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-known-bad","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"known":{known}}}"#,
                cat_board()
            )))
            .unwrap_err();
            assert!(err.starts_with("known: "), "{err}");
        }
    }

    #[test]
    fn a_three_player_sim_takes_what_the_next_player_holds_alone() {
        alone("page::tests::a_three_player_sim_takes_what_the_next_player_holds");
    }

    // its rules join the cached rules names, which the rules names test counts
    #[test]
    #[ignore = "run alone by a_three_player_sim_takes_what_the_next_player_holds_alone"]
    fn a_three_player_sim_takes_what_the_next_player_holds() {
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_players = 3;
        page().rules.write().unwrap().insert(
            "three-players".into(),
            Rules::new(game_config).unwrap().into(),
        );
        tiny_lexicon("tiny-sim-known-three");
        let request = |more: &str| {
            sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-known-three","leave":"noleave","rules":"three-players","scores":[0,0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":2,"seed":7{more}}}"#,
                cat_board()
            ))
        };
        let handle = page()
            .sim_new(&request(&format!(r#","known":[{E},{E},0]"#)))
            .unwrap();
        let none = page().sim_new(&request("")).unwrap();
        assert_ne!(rolled(handle, 20), rolled(none, 20));
        page().sim_free(none).unwrap();
        page().sim_free(handle).unwrap();
        let kept = format!(r#","kept":[{{"tiles":[{E}],"weight":1}}]"#);
        page()
            .sim_free(page().sim_new(&request(&kept)).unwrap())
            .unwrap();
        let inference = {
            let _one = one_infer_test();
            let answer = report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-known-three","leave":"noleave","rules":"CrosswordGame","play":{CATS},"fuzz":{}}}"#,
                    cat_board(),
                    infer::FUZZ
                )))
                .unwrap(),
            );
            assert!(answer["count"].as_u64().unwrap() > 0);
            answer["handle"].as_u64().unwrap() as u32
        };
        let inferred = format!(r#","inferred":{inference}"#);
        page()
            .sim_free(page().sim_new(&request(&inferred)).unwrap())
            .unwrap();
        page().infer_free(inference).unwrap();
    }

    #[test]
    fn candidates_join_pause_resume_and_leave_between_steps() {
        let sim = cat_sim("tiny-sim-change");
        step(sim, r#"{"iterations":4,"prune":false}"#);
        // AT joins; CATS is in already, and stays as it stands
        let answer = report(&sim_add(sim, &format!("[{AT},{CATS}]")).unwrap());
        assert_eq!(answer[0]["was"], "absent");
        assert_eq!(answer[1]["was"], "running");
        // a play as analyze lists one: its score recounted, its static equity
        assert_eq!(answer[1]["play"]["score"], 6);
        assert!(answer[1]["play"]["equity"].is_number());
        assert_eq!(
            ns(&step(sim, r#"{"iterations":1,"prune":false}"#)),
            [5, 5, 1]
        );

        // a play the rack cannot make refuses the whole change, naming it, and
        // nothing joins
        let off = r#"{"action":"play","down":true,"lane":8,"idx":6,"word":[26,0],"bonus":0,"challenged_off":false}"#;
        let err = sim_add(sim, &format!("[{SCAT},{off}]")).unwrap_err();
        assert!(err.starts_with("plays[1]: "), "{err}");
        assert_eq!(
            ns(&step(sim, r#"{"iterations":0,"prune":false}"#)),
            [5, 5, 1]
        );

        // paused, a candidate keeps its rollouts and runs no more; resumed, it
        // runs again from the next iteration
        let answer = report(
            &page()
                .sim_change(sim, &format!("[{PASS}]"), SimChange::Pause)
                .unwrap(),
        );
        assert_eq!(answer[0]["was"], "running");
        let stepped = step(sim, r#"{"iterations":3,"prune":false}"#);
        assert_eq!(ns(&stepped), [8, 5, 4]);
        assert_eq!(states(&stepped), ["running", "paused", "running"]);
        page()
            .sim_change(sim, &format!("[{PASS}]"), SimChange::Resume)
            .unwrap();
        assert_eq!(
            ns(&step(sim, r#"{"iterations":1,"prune":false}"#)),
            [9, 6, 5]
        );

        // removed, a candidate's rollouts are forgotten, and added again it
        // starts anew; one not in the sim is left as it is
        let answer = report(
            &page()
                .sim_change(sim, &format!("[{PASS},{PASS}]"), SimChange::Remove)
                .unwrap(),
        );
        assert_eq!(
            (answer[0]["was"].clone(), answer[1]["was"].clone()),
            ("running".into(), "absent".into())
        );
        sim_add(sim, &format!("[{PASS}]")).unwrap();
        assert_eq!(
            ns(&step(sim, r#"{"iterations":1,"prune":false}"#)),
            [10, 6, 1]
        );
        page().sim_free(sim).unwrap();
    }

    // a sim takes a phony, which stands as one no one challenged would; a play
    // with a challenge's bonus; a play challenged off the board. That last
    // scores nothing. It rolls out as a pass does but for its turn. Each is a
    // candidate of its own.
    #[test]
    fn a_sim_takes_a_phony_a_bonus_and_a_play_challenged_off() {
        let sim = cat_sim("tiny-sim-phony");
        // E below the T of CAT: TE down, a word the tiny lexicon lacks
        let te = r#"{"action":"play","down":true,"lane":8,"idx":7,"word":[0,5]"#;
        let (phony, plus5, off) = (
            format!(r#"{te},"bonus":0,"challenged_off":false}}"#),
            format!(r#"{te},"bonus":5,"challenged_off":false}}"#),
            format!(r#"{te},"bonus":0,"challenged_off":true}}"#),
        );
        let answer = report(&sim_add(sim, &format!("[{phony},{plus5},{off}]")).unwrap());
        for held in answer.as_array().unwrap() {
            assert_eq!(held["was"], "absent");
        }
        let score = answer[0]["play"]["score"].as_i64().unwrap();
        assert!(score > 0);
        assert_eq!(answer[1]["play"]["score"].as_i64().unwrap(), score + 5);
        assert_eq!(answer[2]["play"]["score"], 0);
        assert_eq!(answer[2]["challenged_off"], true);
        assert!(answer[0].get("challenged_off").is_none());
        // challenged off, it keeps the rack whole: a pass's static equity
        let pass = report(&sim_add(sim, &format!("[{PASS}]")).unwrap());
        assert_eq!(pass[0]["was"], "running");
        assert_eq!(answer[2]["play"]["equity"], pass[0]["play"]["equity"]);
        // a play challenged off scores nothing, so takes no bonus
        let both = format!(r#"{te},"bonus":5,"challenged_off":true}}"#);
        let err = sim_add(sim, &format!("[{both}]")).unwrap_err();
        assert!(err.starts_with("plays[0]: "), "{err}");

        // CATS, the pass, the phony, it with its bonus, it challenged off
        let stepped = step(sim, r#"{"iterations":6,"prune":false}"#);
        assert_eq!(ns(&stepped), [6, 6, 6, 6, 6]);
        let c = stepped["candidates"].as_array().unwrap();
        assert_eq!(c[4]["challenged_off"], true);
        // on the same draws, challenged off rolls out as the pass does
        assert_eq!(c[4]["plies"], c[1]["plies"]);
        assert_eq!(c[4]["equity"], c[1]["equity"]);
        // and the bonus is five more points of spread on every rollout
        let mean = |i: usize| c[i]["equity"]["mean"].as_f64().unwrap();
        assert!((mean(3) - mean(2) - 5.0).abs() < 1e-9, "{c:?}");

        // the flag is part of which candidate a play names
        let removed = report(
            &page()
                .sim_change(sim, &format!("[{off}]"), SimChange::Remove)
                .unwrap(),
        );
        assert_eq!(removed[0]["was"], "running");
        let left = step(sim, r#"{"iterations":0,"prune":false}"#);
        assert_eq!(ns(&left), [6, 6, 6, 6]);
        assert!(
            (left["candidates"].as_array().unwrap().iter())
                .all(|c| c.get("challenged_off").is_none())
        );
        page().sim_free(sim).unwrap();
    }

    // a one-tile play is one candidate whichever way it is written: held
    // across where its tile makes an across word, as wolges's scorer holds it
    #[test]
    fn a_one_tile_play_is_one_candidate_whichever_way_it_is_written() {
        // CAT, and an A below its C: a T right of that A makes AT across and,
        // under CAT's A, AT down
        let mut board = vec![vec![0i8; 15]; 15];
        board[7][6] = C as i8;
        board[7][7] = A as i8;
        board[7][8] = T as i8;
        board[8][6] = A as i8;
        let sim = sim_of(
            "tiny-sim-one-tile",
            &serde_json::to_string(&board).unwrap(),
            "",
        );
        let down = sim_play(&format!(
            r#"{{"action":"play","down":true,"lane":7,"idx":7,"word":[0,{T}]}}"#
        ));
        let across = sim_play(&format!(
            r#"{{"action":"play","down":false,"lane":8,"idx":6,"word":[0,{T}]}}"#
        ));
        let answer = report(&sim_add(sim, &format!("[{down},{across}]")).unwrap());
        assert_eq!(
            (answer[0]["was"].clone(), answer[1]["was"].clone()),
            ("absent".into(), "running".into())
        );
        assert_eq!(answer[0]["play"], answer[1]["play"]);
        assert_eq!(answer[0]["play"]["down"], false);
        page().sim_free(sim).unwrap();
    }

    // a candidate behind the leader on the draws they share is pruned at a
    // look and stepped no more; without pruning, every candidate runs on
    #[test]
    fn a_sim_prunes_what_is_behind_the_leader() {
        // the pass keeps the S that hooks CATS later, so it is behind by under
        // two points a draw, so by little in the chance to win, and it takes a
        // while to tell
        let sim = cat_sim("tiny-sim-prune");
        let answer = step(sim, &format!(r#"{{"iterations":256,{}}}"#, pruning(0.0)));
        assert_eq!(states(&answer), ["running", "pruned"]);
        let n = ns(&answer);
        assert_eq!(n[0], 256);
        assert!(
            n[1] < 256 && n[1].is_multiple_of(move_picker::PRUNE_CADENCE),
            "{n:?}"
        );
        // the caller's settings, not wolges's: looks every 3 iterations prune
        // the pass at a multiple of 3 that no look every 16 would have had,
        // and a z no difference reaches prunes nothing
        let settings = |every: u64, z: f64| {
            let sim = cat_sim("tiny-sim-prune");
            let answer = step(
                sim,
                &format!(
                    r#"{{"iterations":256,"prune":true,"prune_every":{every},"prune_z":{z:?},"prune_decided":0}}"#
                ),
            );
            page().sim_free(sim).unwrap();
            (states(&answer), ns(&answer))
        };
        let z = move_picker::paired_z(move_picker::DEFAULT_NUM_SIM_ITERS);
        let (states3, n3) = settings(3, z);
        assert_eq!(states3, ["running", "pruned"]);
        assert!(
            n3[1].is_multiple_of(3) && !n3[1].is_multiple_of(16),
            "{n3:?}"
        );
        assert_eq!(settings(16, 1000.0).0, ["running", "running"]);
        // a pruned candidate is resumed as a paused one is
        page()
            .sim_change(sim, &format!("[{PASS}]"), SimChange::Resume)
            .unwrap();
        assert_eq!(
            states(&step(sim, r#"{"iterations":1,"prune":false}"#)),
            ["running", "running"]
        );
        page().sim_free(sim).unwrap();
        let sim = cat_sim("tiny-sim-prune");
        let answer = step(sim, r#"{"iterations":64,"prune":false}"#);
        assert_eq!(states(&answer), ["running", "running"]);
        assert_eq!(ns(&answer), [64, 64]);
        // with nothing running, a step steps nothing
        page()
            .sim_change(sim, &format!("[{CATS},{PASS}]"), SimChange::Pause)
            .unwrap();
        assert_eq!(step(sim, r#"{"iterations":5,"prune":false}"#)["stepped"], 0);
        page().sim_free(sim).unwrap();
    }

    #[test]
    fn a_pinned_candidate_is_never_pruned_until_unpinned() {
        let sim = cat_sim("tiny-sim-prune");
        let pin = |change: sim::SimChange| {
            let answer = page()
                .sim_change(sim, &format!("[{PASS}]"), change)
                .unwrap();
            serde_json::from_str::<serde_json::Value>(&answer).unwrap()[0]["was"].clone()
        };
        assert_eq!(pin(sim::SimChange::Pin), "running");
        let answer = step(sim, &format!(r#"{{"iterations":256,{}}}"#, pruning(0.0)));
        assert_eq!(states(&answer), ["running", "running"]);
        assert_eq!(ns(&answer), [256, 256]);
        assert_eq!(answer["candidates"][1]["pinned"], true);
        assert_eq!(pin(sim::SimChange::Unpin), "running");
        let answer = step(sim, &format!(r#"{{"iterations":256,{}}}"#, pruning(0.0)));
        assert_eq!(states(&answer), ["running", "pruned"]);
        assert!(answer["candidates"][1].get("pinned").is_none());
        assert_eq!(pin(sim::SimChange::Pin), "pruned");
        let answer = step(sim, r#"{"iterations":1,"prune":false}"#);
        assert_eq!(states(&answer), ["running", "running"]);
        page().sim_free(sim).unwrap();
    }

    // a sim prunes by the chance to win, the leader the play a page sorting by
    // it lists first; but a candidate whose game is decided as the leader's
    // is, both won or both lost, by equity
    #[test]
    fn a_sim_prunes_by_the_chance_to_win_and_decided_games_by_equity() {
        // a step says whether it prunes, and to prune gives every setting,
        // each in range
        let asked =
            |json: &str| pruning_of(&serde_json::from_str(&sim_step_request(json)).unwrap());
        assert!(asked(r#"{"prune":false}"#).unwrap().is_none());
        let given = asked(r#"{"prune":true,"prune_every":16,"prune_z":3.5,"prune_decided":0.5}"#)
            .unwrap()
            .unwrap();
        assert_eq!((given.every.get(), given.z, given.decided), (16, 3.5, 0.5));
        let below = asked(r#"{"prune":true,"prune_every":16,"prune_z":-1,"prune_decided":0.5}"#)
            .unwrap()
            .unwrap();
        assert_eq!(below.z, -1.0);
        let wide = asked(r#"{"prune":true,"prune_every":16,"prune_z":3.5,"prune_decided":0.6}"#)
            .unwrap()
            .unwrap();
        assert_eq!(wide.decided, 0.6);
        for (json, said) in [
            (r#""prune_z":3.5,"prune_decided":0.001"#, "prune_every: "),
            (r#""prune_every":16,"prune_decided":0.001"#, "prune_z: "),
            (r#""prune_every":16,"prune_z":3.5"#, "prune_decided: "),
            (
                r#""prune_every":0,"prune_z":3.5,"prune_decided":0.001"#,
                "prune_every: ",
            ),
            (
                r#""prune_every":16,"prune_z":3.5,"prune_decided":1.1"#,
                "prune_decided: ",
            ),
            (
                r#""prune_every":16,"prune_z":3.5,"prune_decided":-0.1"#,
                "prune_decided: ",
            ),
        ] {
            let err = asked(&format!(r#"{{"prune":true,{json}}}"#)).err().unwrap();
            assert!(err.starts_with(said), "{json}: {err}");
        }

        // a sim far ahead: every rollout's chance to win is within 0.001 of 1,
        // though not 1 itself. Given that margin, CATS and the pass are
        // compared by equity, and the pass, which scores nothing now, is
        // pruned; by default neither game is decided, and chances to win this
        // near each other prune neither
        tiny_lexicon("tiny-sim-decided");
        let far_ahead = || {
            let sim = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-sim-decided","leave":"noleave","rules":"CrosswordGame","scores":[1000,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"seed":7}}"#,
                cat_board()
            )))
            .unwrap();
            sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
            sim
        };
        let sim = far_ahead();
        let err = page()
            .sim_step(
                sim,
                &sim_step_request(&format!(r#"{{"iterations":1,{}}}"#, pruning(1.1))),
            )
            .unwrap_err();
        assert!(err.starts_with("prune_decided: "), "{err}");
        let answer = step(sim, &format!(r#"{{"iterations":256,{}}}"#, pruning(0.001)));
        assert_eq!(states(&answer), ["running", "pruned"]);
        for c in 0..2 {
            let win = answer["candidates"][c]["win"]["mean"].as_f64().unwrap();
            assert!((0.999..1.0).contains(&win), "{win}");
        }
        page().sim_free(sim).unwrap();
        let sim = far_ahead();
        let answer = step(sim, &format!(r#"{{"iterations":256,{}}}"#, pruning(0.0)));
        assert_eq!(states(&answer), ["running", "running"]);
        assert_eq!(ns(&answer), [256, 256]);
        page().sim_free(sim).unwrap();
    }

    // each candidate against a play: its chance to win, equity, and objective
    // less that play's, on the iterations both ran
    #[test]
    fn a_sim_compares_its_candidates_against_a_play() {
        let sim = cat_sim("tiny-sim-against");
        step(sim, r#"{"iterations":6,"prune":false}"#);
        sim_add(sim, &format!("[{AT}]")).unwrap();
        let answer = step(
            sim,
            &format!(r#"{{"iterations":4,"prune":false,"against":{CATS}}}"#),
        );
        let against = |c: usize, stat: &str| answer["candidates"][c]["against"][stat].clone();
        for stat in ["win", "equity", "objective"] {
            assert_eq!(
                against(0, stat),
                serde_json::json!({"n": 10, "mean": 0.0, "variance": 0.0})
            );
            assert_eq!(against(1, stat)["n"], 10);
            assert_eq!(against(2, stat)["n"], 4);
            assert!(against(1, stat)["mean"].as_f64().unwrap() < 0.0, "{stat}");
            // the pass and CATS ran the same iterations: the mean of the
            // difference is the difference of the means, the objective's as
            // the rollouts made it
            let mean = |c: usize| answer["candidates"][c][stat]["mean"].as_f64().unwrap();
            assert!(
                (against(1, stat)["mean"].as_f64().unwrap() - (mean(1) - mean(0))).abs() < 1e-9,
                "{stat}"
            );
        }
        // without one, none
        assert!(
            step(sim, r#"{"iterations":0,"prune":false}"#)["candidates"][0]
                .get("against")
                .is_none()
        );
        // a play not in the sim: refused before any step
        let err = page()
            .sim_step(
                sim,
                &sim_step_request(&format!(
                    r#"{{"iterations":3,"prune":false,"against":{SCAT}}}"#
                )),
            )
            .unwrap_err();
        assert_eq!(err, "against: not in the sim");
        assert_eq!(
            step(sim, r#"{"iterations":0,"prune":false}"#)["iterations"],
            10
        );
        page().sim_free(sim).unwrap();
    }

    #[test]
    fn a_sim_keeps_its_graph_evicted_and_a_freed_sim_is_gone() {
        let sim = cat_sim("tiny-sim-free");
        let before = step(sim, r#"{"iterations":4,"prune":false}"#);
        // the name can go while the sim lives: the sim keeps the graph it was
        // made with and steps on it as before
        assert!(page().evict_kwg("tiny-sim-free").unwrap());
        let after = step(sim, r#"{"iterations":4,"prune":false}"#);
        assert_eq!(after["iterations"], 8);
        assert_eq!(
            before["candidates"].as_array().unwrap().len(),
            after["candidates"].as_array().unwrap().len()
        );
        // a sim of a lexicon no longer cached
        let err = page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[{S}],"board":{},"lexicon":"tiny-sim-free","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4}}"#,
            cat_board()
        )))
        .unwrap_err();
        assert_eq!(err, "missing kwg");
        page().sim_free(sim).unwrap();
        for err in [
            page()
                .sim_step(sim, &sim_step_request(r#"{"iterations":1,"prune":false}"#))
                .unwrap_err(),
            sim_add(sim, &format!("[{PASS}]")).unwrap_err(),
            page().sim_free(sim).unwrap_err(),
        ] {
            assert!(err.contains("freed"), "{err}");
        }
    }

    // two sims' shared candidates, in the first's order, each with its change
    // in the chance to win and in equity, the change's error from both sims'
    // variances, its z, and whether that is past prune_z split over them; a
    // sim against itself changes nothing
    #[test]
    fn two_sims_compare_their_shared_candidates() {
        let lexicon = "tiny-sim-compare";
        tiny_lexicon(lexicon);
        let sim_of = |seed: u64| {
            page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":2,"seed":{seed}}}"#,
                cat_board()
            )))
            .unwrap()
        };
        let (one, two) = (sim_of(7), sim_of(8));
        sim_add(one, &format!("[{CATS},{PASS},{AT}]")).unwrap();
        sim_add(two, &format!("[{PASS},{CATS}]")).unwrap();
        let a = step(one, r#"{"iterations":20,"prune":false}"#);
        let b = step(two, r#"{"iterations":30,"prune":false}"#);
        let answer = report(&page().sim_compare(one, two, r#"{"prune_z":2.0}"#).unwrap());
        // the noise z as the answer carries it, through serde_json both ways
        let noise_z = serde_json::to_string(&move_picker::z_among(2.0, 2)).unwrap();
        let noise_z: serde_json::Value = serde_json::from_str(&noise_z).unwrap();
        assert_eq!(answer["noise_z"], noise_z);
        let rows = answer["candidates"].as_array().unwrap();
        // AT is the first sim's alone
        assert_eq!(rows.len(), 2);
        for (row, (i, j)) in rows.iter().zip([(0, 1), (1, 0)]) {
            let (mine, theirs) = (&a["candidates"][i], &b["candidates"][j]);
            assert_eq!(row["play"], mine["play"]);
            for stat in ["win", "equity"] {
                let mean = |c: &serde_json::Value| c[stat]["mean"].as_f64().unwrap();
                let var = |c: &serde_json::Value| {
                    c[stat]["variance"].as_f64().unwrap() / c["n"].as_f64().unwrap()
                };
                let change = mean(mine) - mean(theirs);
                let error = (var(mine) + var(theirs)).sqrt();
                let got = &row[stat];
                assert!((got["change"].as_f64().unwrap() - change).abs() < 1e-9);
                assert!((got["error"].as_f64().unwrap() - error).abs() < 1e-9);
                if error > 0.0 {
                    let z = got["z"].as_f64().unwrap();
                    assert!((z - change / error).abs() < 1e-6);
                    assert_eq!(got["beyond"], z.abs() > answer["noise_z"].as_f64().unwrap());
                } else {
                    assert!(got["z"].is_null() && got["beyond"] == false, "{got}");
                }
            }
        }
        let same = report(&page().sim_compare(one, one, r#"{"prune_z":2.0}"#).unwrap());
        for row in same["candidates"].as_array().unwrap() {
            for stat in ["win", "equity"] {
                assert_eq!(row[stat]["change"], 0.0, "{row}");
                assert_eq!(row[stat]["beyond"], false, "{row}");
            }
        }
        // a freed sim is refused
        page().sim_free(two).unwrap();
        let err = page()
            .sim_compare(one, two, r#"{"prune_z":2.0}"#)
            .unwrap_err();
        assert!(err.contains("freed"), "{err}");
        page().sim_free(one).unwrap();
    }

    // an opponent that knows none of the lexicon's words places no tile in a
    // rollout, so its plies score nothing, while the mover's do; a word of a
    // tile outside the alphabet is refused
    #[test]
    fn a_sims_opponent_never_plays_a_word_it_does_not_know() {
        let lexicon = "tiny-sim-unknown";
        tiny_lexicon(lexicon);
        let every = [
            [A, T].to_vec(),
            vec![T, A],
            vec![A, S],
            vec![E, S],
            vec![E, T],
            vec![C, A, T],
            vec![A, C, T],
            vec![C, A, T, S],
            vec![S, C, A, T],
            vec![A, C, T, S],
            vec![E, A, T],
            vec![A, T, E],
            vec![T, E, A],
            vec![E, T, A],
            vec![E, A, T, S],
            vec![S, E, A, T],
            vec![T, E, A, S],
            vec![S, A, T],
            vec![S, E, T],
        ];
        let request = |unknown: &str| {
            sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":4,"seed":7,"opponent_unknown":{unknown}}}"#,
                cat_board()
            ))
        };
        let sim = page()
            .sim_new(&request(&serde_json::to_string(&every).unwrap()))
            .unwrap();
        sim_add(sim, &format!("[{PASS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":20,"prune":false}"#);
        let plies = answer["candidates"][0]["plies"].as_array().unwrap();
        let mut mover_scored = 0.0;
        for ply in plies {
            let score = ply["score"]["mean"].as_f64().unwrap();
            if ply["player"] == 1 {
                assert_eq!(score, 0.0, "{ply}");
            } else {
                mover_scored += score;
            }
        }
        assert!(mover_scored > 0.0, "{answer}");
        page().sim_free(sim).unwrap();
    }

    // with compare_random, each candidate is also rolled out with the
    // opponent's rack random, paired by iteration: where nothing of that rack
    // is known, the two arms are one, so every change is 0, of no error, z 0,
    // and none beyond noise_z, the step's prune_z split over the candidates
    // (z_among); without it, change and noise_z are null
    #[test]
    fn a_sims_random_arm_pairs_each_candidate_with_itself() {
        let lexicon = "tiny-sim-random-arm";
        tiny_lexicon(lexicon);
        let request = |known: &str| {
            sim_new_request(&format!(
                r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":2,"seed":7,"compare_random":true,"known":{known}}}"#,
                cat_board()
            ))
        };
        let sim = page().sim_new(&request("[]")).unwrap();
        sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        let stepped = r#"{"iterations":12,"prune":false,"prune_z":2.0}"#;
        let answer = step(sim, stepped);
        // the split as the answer's JSON carries it
        let noise_z = serde_json::to_string(&move_picker::z_among(2.0, 2)).unwrap();
        let noise_z = serde_json::from_str::<f64>(&noise_z).unwrap();
        assert_eq!(answer["noise_z"].as_f64(), Some(noise_z), "{answer}");
        for c in answer["candidates"].as_array().unwrap() {
            let change = &c["change"];
            assert_eq!(change["n"], 12, "{c}");
            for field in ["equity", "equity_se", "win", "win_se", "z"] {
                assert_eq!(change[field], 0.0, "{c}");
            }
            assert_eq!(change["beyond"], false, "{c}");
        }
        page().sim_free(sim).unwrap();
        // with tiles known, the arms differ, each pair on the same iteration
        let sim = page().sim_new(&request(&format!("[{S},{E}]"))).unwrap();
        sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
        let answer = step(sim, stepped);
        assert_eq!(answer["noise_z"].as_f64(), Some(noise_z), "{answer}");
        for c in answer["candidates"].as_array().unwrap() {
            let change = &c["change"];
            let (win, win_se) = (
                change["win"].as_f64().unwrap(),
                change["win_se"].as_f64().unwrap(),
            );
            let z = if win_se > 0.0 { win / win_se } else { 0.0 };
            assert!((change["z"].as_f64().unwrap() - z).abs() < 1e-9, "{c}");
            let beyond = win_se > 0.0 && z.abs() > noise_z;
            assert_eq!(change["beyond"], beyond, "{c}");
            assert!(change["equity_se"].as_f64().unwrap() >= 0.0, "{c}");
        }
        page().sim_free(sim).unwrap();
        // without the arm, no candidate says it
        let sim = page()
            .sim_new(
                &request("[]").replace(r#""compare_random":true"#, r#""compare_random":false"#),
            )
            .unwrap();
        sim_add(sim, &format!("[{PASS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":1,"prune":false,"prune_z":2.0}"#);
        assert!(answer["candidates"][0]["change"].is_null(), "{answer}");
        assert!(answer["noise_z"].is_null(), "{answer}");
        page().sim_free(sim).unwrap();
    }

    // each ply names the player playing it, the players taking turns from the
    // opponent's reply on, and the mover's lead through it: on one rollout,
    // the candidate's score, plus the mover's scores, less the opponent's
    #[test]
    fn a_sims_plies_say_whose_they_are_and_the_lead_through_them() {
        let lexicon = "tiny-sim-plies-lead";
        tiny_lexicon(lexicon);
        let sim = page().sim_new(&sim_new_request(&format!(
            r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":3,"seed":7}}"#,
            cat_board()
        )))
        .unwrap();
        sim_add(sim, &format!("[{CATS}]")).unwrap();
        let answer = step(sim, r#"{"iterations":1,"prune":false}"#);
        let cats = &answer["candidates"][0];
        let mut lead = cats["play"]["score"].as_f64().unwrap();
        for (i, ply) in cats["plies"].as_array().unwrap().iter().enumerate() {
            let player = (1 + i) % 2;
            assert_eq!(ply["player"], player, "{ply}");
            let score = ply["score"]["mean"].as_f64().unwrap();
            lead += if player == 0 { score } else { -score };
            assert!(
                (ply["lead"]["mean"].as_f64().unwrap() - lead).abs() < 1e-9,
                "{ply}"
            );
        }
        page().sim_free(sim).unwrap();
    }

    // a leave of six tiles drawing one from S, S, and E: the racks with S (two
    // ways) and with E (one way), each worth the equity of its best play, as
    // analyze lists it first; prepared once, each draw asked answers its
    // value, that less the mean, and the shares below and equal weighed by
    // those ways, by hand, and the same mean and deviation
    #[test]
    fn a_draws_value_is_weighed_over_every_draw_the_bag_allowed() {
        let lexicon = "tiny-draw-value";
        tiny_lexicon(lexicon);
        // nothing is asked of before a prepare
        let err = page()
            .draw_value_of(&format!(r#"{{"drawn":[{S}]}}"#))
            .unwrap_err();
        assert!(err.contains("draw_value_prepare"), "{err}");
        let kept = [A, T, A, T, A, T];
        // on the cat board, each rack generated (few draws); on the empty
        // board, the census sheet
        let empty_board = serde_json::to_string(&vec![vec![0i8; 15]; 15]).unwrap();
        for board in [cat_board(), empty_board] {
            let best = |tile: u8| {
                let rack = [&kept[..], &[tile]].concat();
                let answer = report(
                    &page().analyze(&format!(
                            r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","count":1,"exchanges":0,"pass_as_candidate":false}}"#,
                        ))
                    .unwrap(),
                );
                answer[0]["equity"].as_f64().unwrap()
            };
            let (s, e) = (best(S), best(E));
            let mean = (2.0 * s + e) / 3.0;
            let sd = ((2.0 * s * s + e * e) / 3.0 - mean * mean).max(0.0).sqrt();
            let close = |got: &serde_json::Value, want: f64| {
                assert!((got.as_f64().unwrap() - want).abs() < 1e-9, "{got} {want}");
            };
            let prepared = report(
                &page().draw_value_prepare(&format!(
                    r#"{{"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","kept":{kept:?},"unseen":[{S},{S},{E}]}}"#,
                ))
                .unwrap(),
            );
            close(&prepared["mean"], mean);
            close(&prepared["sd"], sd);
            assert_eq!(prepared["draws"], 3, "{prepared}");
            for (drawn, value, others) in [(S, s, e), (E, e, s), (S, s, e)] {
                let answer = report(
                    &page()
                        .draw_value_of(&format!(r#"{{"drawn":[{drawn}]}}"#))
                        .unwrap(),
                );
                close(&answer["value"], value);
                close(&answer["vs_average"], value - mean);
                assert_eq!(answer["mean"], prepared["mean"], "{answer}");
                assert_eq!(answer["sd"], prepared["sd"], "{answer}");
                let (mine, theirs) = if drawn == S { (2.0, 1.0) } else { (1.0, 2.0) };
                let below = if others < value { theirs / 3.0 } else { 0.0 };
                let equal = if others == value { 1.0 } else { mine / 3.0 };
                close(&answer["below"], below);
                close(&answer["equal"], equal);
                assert_eq!(answer["draws"], 3, "{answer}");
            }
        }
        // tiles drawn that are no draw prepared, or past the alphabet, are
        // refused
        for drawn in [format!("[{E},{E}]"), "[99]".to_string()] {
            let err = page()
                .draw_value_of(&format!(r#"{{"drawn":{drawn}}}"#))
                .unwrap_err();
            assert!(err.starts_with("drawn: "), "{err}");
        }
        // draw_value_step to its end answers as draw_value_prepare does,
        // however short each step, and leaves the same draws prepared; one let
        // go on the way leaves none
        for (board, kept, unseen) in [
            (cat_board(), vec![A, T, A, T], vec![S, S, E, T, B]),
            (cat_board(), vec![], [[S, E, A, T], [B, D, E, A]].concat()),
            (
                serde_json::to_string(&vec![vec![0i8; 15]; 15]).unwrap(),
                vec![A, T],
                [&[S, S, E, T, B, B, 0], &[A, A, T, D, D, I, G][..]].concat(),
            ),
        ] {
            let request = format!(
                r#"{{"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","kept":{kept:?},"unseen":{unseen:?}}}"#,
            );
            let drawn = format!(r#"{{"drawn":{:?}}}"#, &unseen[..7 - kept.len()]);
            let whole = page().draw_value_prepare(&request).unwrap();
            let value = page().draw_value_of(&drawn).unwrap();
            let step = |handle| timed(|| page().draw_value_step(handle, r#"{"ms":0}"#));
            let dropped = page().draw_value_new(&request).unwrap();
            step(dropped).unwrap();
            page().draw_value_free(dropped).unwrap();
            assert!(page().draw_value_of(&drawn).is_err());
            assert_eq!(
                step(dropped),
                Err(format!("draw_value {dropped}: none such, or freed"))
            );
            let handle = page().draw_value_new(&request).unwrap();
            let (mut steps, mut walked) = (1, 0.0);
            let last = loop {
                let answer = step(handle).unwrap();
                let told = report(&answer);
                if told["done"] == true {
                    break answer;
                }
                assert!((walked..=1.0).contains(&told["walked"].as_f64().unwrap()));
                walked = told["walked"].as_f64().unwrap();
                steps += 1;
            };
            assert!(steps > 3);
            assert_eq!(
                last,
                format!(r#"{{"done":true,"walked":1.0,"answer":{whole}}}"#)
            );
            assert_eq!(page().draw_value_of(&drawn).unwrap(), value);
            assert_eq!(step(handle), Err(format!("draw_value {handle} is done")));
            page().draw_value_free(handle).unwrap();
        }
    }

    // analyze lists a pass among the plays when pass_as_candidate asks, and
    // otherwise only when no other play is possible
    #[test]
    fn analyze_lists_a_pass_when_asked() {
        let lexicon = "tiny-analyze-pass";
        tiny_lexicon(lexicon);
        let passes = |as_candidate: bool| {
            let answer = report(
                &page().analyze(&format!(
                        r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","count":1000,"exchanges":0,"pass_as_candidate":{as_candidate}}}"#,
                        cat_board()
                    ))
                .unwrap(),
            );
            let plays = answer.as_array().unwrap();
            assert!(plays.iter().any(|play| play["action"] == "play"));
            (plays.iter())
                .filter(|play| {
                    play["action"] == "exchange" && play["tiles"] == serde_json::json!([])
                })
                .count()
        };
        assert_eq!(passes(true), 1);
        assert_eq!(passes(false), 0);
    }

    // analyze_step to its end answers as analyze does, to the letter, however
    // short each step, with others' jobs on the way
    #[test]
    fn an_analyze_in_steps_answers_as_one_whole() {
        for (lexicon, rules, jumbled) in [
            ("steps-analyze", "CrosswordGame", false),
            ("steps-analyze-jumbled", "WordSmog", true),
        ] {
            many_lexicon(lexicon, jumbled);
            let empty = serde_json::to_string(&vec![vec![0i8; 15]; 15]).unwrap();
            for (board, count, pass) in [
                (cat_board(), 1, false),
                (cat_board(), 9, true),
                (cat_board(), usize::MAX, false),
                (empty.clone(), 9, false),
                (empty, usize::MAX, true),
            ] {
                let request = format!(
                    r#"{{"rack":[{A},{C},{E},{S},{T},0,0],"board":{board},"count":{count},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","exchanges":0,"pass_as_candidate":{pass}}}"#,
                );
                let whole = page().analyze(&request).unwrap();
                let step = |handle, count: &str| {
                    let req = format!(r#"{{"ms":0,"count":{count}}}"#);
                    timed(|| page().analyze_step(handle, &req))
                };
                let [handle, other] = [0; 2].map(|_| page().analyze_new(&request).unwrap());
                let mut walked = 0.0;
                let last = loop {
                    step(other, "0").unwrap_or_default();
                    let answer = step(handle, "null").unwrap();
                    let told = report(&answer);
                    if told["done"] == true {
                        break answer;
                    }
                    assert!((walked..=1.0).contains(&told["walked"].as_f64().unwrap()));
                    walked = told["walked"].as_f64().unwrap();
                    let not_done = Err(format!("analyze {handle} is not done"));
                    assert_eq!(page().analyze_part(handle, 0, 1), not_done);
                };
                // a short list is sorted and written in one step
                assert!(count < 10 || walked > 0.0, "{rules} {count}");
                assert!(
                    last == format!(r#"{{"done":true,"walked":1.0,"answer":{whole}}}"#),
                    "{rules} {count}"
                );
                assert_eq!(
                    step(handle, "null"),
                    Err(format!("analyze {handle} is done"))
                );
                // an answer cut short after some of it is written, and one of
                // no plays: the parts of each are the whole
                let cut = page().analyze_new(&request).unwrap();
                while report(&step(cut, "null").unwrap())["walked"].as_f64() <= Some(0.7) {}
                let cut_at = step(cut, "1");
                let other_at = page().analyze_step(other, r#"{"ms":null,"count":0}"#);
                let done = r#"{"done":true,"walked":1.0,"answer":["#;
                assert_eq!(
                    other_at.unwrap_or(format!("{done}]}}")),
                    format!("{done}]}}")
                );
                if let Ok(told) = cut_at {
                    assert_eq!(report(&told)["answer"].as_array().unwrap().len(), 1);
                }
                for job in [handle, other, cut] {
                    for each in [3, 64, u32::MAX] {
                        let part = |from, count| page().analyze_part(job, from, count).unwrap();
                        assert!(in_parts(each, part) == whole, "{rules} {count} {each}");
                    }
                    page().analyze_free(job).unwrap();
                    let gone = format!("analyze {job}: none such, or freed");
                    assert_eq!(page().analyze_part(job, 0, 1), Err(gone));
                }
            }
        }
    }

    // a sim's draws are its seed's, stratified or not: two sims of one seed
    // and one choice answer alike
    #[test]
    fn a_sims_draws_are_its_seeds_stratified_or_not() {
        let lexicon = "tiny-sim-stratified";
        tiny_lexicon(lexicon);
        for stratified in [true, false] {
            let answers = [0, 1].map(|_| {
                let sim = page().sim_new(&sim_new_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":2,"seed":7,"stratified":{stratified}}}"#,
                    cat_board()
                )))
                .unwrap();
                sim_add(sim, &format!("[{CATS},{PASS}]")).unwrap();
                let answer = step(sim, r#"{"iterations":8,"prune":false}"#);
                page().sim_free(sim).unwrap();
                answer
            });
            assert_eq!(answers[0], answers[1], "{stratified}");
        }
    }

    // with exact_emptying, a candidate emptying the bag is valued over every
    // rack the opponent can hold, the same each iteration, and says so with
    // its racks and those it lost or tied; one not emptying it, or the same
    // sim without the switch, says it is not exact
    #[test]
    fn a_sim_values_a_bag_emptying_candidate_over_every_rack() {
        let lexicon = "tiny-sim-exact";
        tiny_lexicon(lexicon);
        let rack = [S, B, D, F, G, H, I];
        // the opponent holds 7 of these 8 distinct tiles, the bag the other
        let others = [E, S, B, D, F, G, H, I];
        let board = late_board(&[&rack[..], &others].concat());
        for exact_emptying in [true, false] {
            let sim = page().sim_new(&sim_new_request(&format!(
                r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":null,"seed":7,"exact_emptying":{exact_emptying}}}"#
            )))
            .unwrap();
            sim_add(sim, &format!("[{LATE_CATS},{PASS}]")).unwrap();
            let answer = step(sim, r#"{"iterations":5,"prune":false}"#);
            let cats = &answer["candidates"][0];
            let pass = &answer["candidates"][1];
            assert_eq!(cats["exact"], exact_emptying, "{cats}");
            assert_eq!(pass["exact"], false, "{pass}");
            assert_eq!(pass["deals"], 0, "{pass}");
            if exact_emptying {
                assert_eq!(cats["deals"], others.len(), "{cats}");
                let lost = cats["lost"].as_u64().unwrap();
                let tied = cats["tied"].as_u64().unwrap();
                assert!(lost + tied <= others.len() as u64, "{cats}");
                // the same value each iteration, and no ply rolled out
                assert_eq!(cats["equity"]["variance"], 0.0, "{cats}");
                assert_eq!(cats["n"], 5, "{cats}");
                let plies = cats["plies"].as_array().unwrap();
                assert!(plies.iter().all(|ply| ply["n"] == 0), "{cats}");
            } else {
                assert_eq!(cats["deals"], 0, "{cats}");
            }
            page().sim_free(sim).unwrap();
        }
    }

    // a sim stopped in each step, between its deals, its plies, and the parts
    // of a jumbled ply, rolls out as one never stopped; racks with blanks,
    // whose best replies are not one deal's alone
    #[test]
    fn a_sim_stopped_in_every_step_rolls_out_as_one_never_stopped() {
        tiny_lexicon("tiny-sim-stopped");
        tiny_lexicon_for("tiny-sim-stopped-jumbled", true);
        let last = [[S, E, T, F, G, H, I], [0, 0, E, S, A, T, H]].concat();
        // for a rollout to search which move is to empty the bag more than
        // once
        let few = [[S, E, T, A, S, E, T], [0, 0, E, S, A, T, I]].concat();
        let search = r#"{"moves":3,"plies":1}"#;
        for (rules, exact_emptying, racks, bag, search) in [
            ("CrosswordGame", true, &last, &[I][..], "null"),
            ("CrosswordGame", false, &last, &[I], "null"),
            ("CrosswordGame", false, &few, &[A, T], search),
            ("CrosswordGame", false, &few, &[A, T, E], search),
            ("CrosswordGame", false, &few, &[A, T, E, S], search),
            ("CrosswordGame", false, &few, &[A, T, E, S, E], search),
            ("WordSmog", true, &last, &[I], "null"),
            ("WordSmog", false, &last, &[I], "null"),
            ("WordSmog", false, &few, &[A, T, E], search),
            ("WordSmog", false, &few, &[A, T, E, S], search),
        ] {
            let rack = &racks[..7];
            let board = late_board_of(rules, &[&racks[..], bag].concat());
            let lexicon = match rules {
                "WordSmog" => "tiny-sim-stopped-jumbled",
                _ => "tiny-sim-stopped",
            };
            let begun = || {
                let sim = page().sim_new(&sim_new_request(&format!(
                    r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"plies":null,"seed":7,"exact_emptying":{exact_emptying},"emptying_search":{search}}}"#
                )))
                .unwrap();
                sim_add(sim, &format!("[{LATE_CATS},{PASS}]")).unwrap();
                sim
            };
            let whole = begun();
            let want = step(whole, r#"{"iterations":20,"prune":false}"#);
            let sim = begun();
            let (mut left, mut steps) = (20, 0);
            let answer = loop {
                // begun in time, and late at every look
                let one = format!(r#"{{"iterations":{left},"ms":1,"prune":false}}"#);
                let answer = ticking(|| step(sim, &one));
                left -= answer["stepped"].as_u64().unwrap();
                steps += 1;
                assert!(
                    steps < 100_000,
                    "{rules} {exact_emptying} {search} {left} left"
                );
                if left == 0 {
                    break answer;
                }
            };
            assert!(steps > 10, "{rules} {exact_emptying} {search} {steps}");
            assert_eq!(
                answer["candidates"], want["candidates"],
                "{rules} {exact_emptying} {search} {bag:?}"
            );
            for sim in [whole, sim] {
                page().sim_free(sim).unwrap();
            }
        }
    }

    // a late board, as json: CAT across row 2 from column 6, and, from row 7
    // on, every other tile but those the racks hold (a blank as an A), which
    // no play can touch, its runs being no words
    fn late_board(racks: &[u8]) -> String {
        late_board_of("CrosswordGame", racks)
    }

    // the same under these rules: their board and their tiles
    fn late_board_of(rules: &str, racks: &[u8]) -> String {
        let game_config = page().rules.read().unwrap()[rules].clone();
        let alphabet = game_config.alphabet();
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for &tile in racks.iter().chain(&[C, A, T]) {
            left[tile as usize] -= 1;
        }
        let dim = game_config.board_layout().dim();
        let mut board = vec![vec![0i8; dim.cols as usize]; dim.rows as usize];
        board[2][6] = C as i8;
        board[2][7] = A as i8;
        board[2][8] = T as i8;
        let mut squares = board[7..].iter_mut().flatten();
        for (tile, &count) in left.iter().enumerate() {
            for _ in 0..count {
                *squares.next().unwrap() = if tile == 0 { -(A as i8) } else { tile as i8 };
            }
        }
        serde_json::to_string(&board).unwrap()
    }

    // an endgame of the late board, player 0 to move, with what more is given
    fn endgame_of(lexicon: &str, rack: &[u8], others: &[u8], more: &str) -> Result<u32, String> {
        tiny_lexicon(lexicon);
        let racks = rack.iter().chain(others).copied().collect::<Vec<_>>();
        page().endgame_new(&endgame_new_request(&format!(
                r#"{{"rack":{rack:?},"board":{},"lexicon":"{lexicon}","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{more}}}"#,
                late_board(&racks)
            )))
    }

    fn endgame_step(handle: u32, req: &str) -> serde_json::Value {
        report(
            &page()
                .endgame_step(handle, &endgame_step_request(req))
                .unwrap(),
        )
    }

    fn with_draws(handle: u32, answer: &serde_json::Value) -> Vec<serde_json::Value> {
        (0..answer["candidates"].as_array().unwrap().len())
            .map(|i| {
                let one = endgame_step(handle, &format!(r#"{{"ms":0,"draws_of":{i}}}"#));
                one["candidates"][i].clone()
            })
            .collect()
    }

    // an answer says what stopped its search short of the end (nothing before
    // a step solves, and nothing once exact), and with tiles in the bag each
    // candidate says the deals it wins, a tie counted half
    #[test]
    fn an_endgame_says_what_stopped_it_and_the_deals_each_play_wins() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        for model in ["info_sets", "random_draws"] {
            let handle = endgame_of(
                "tiny-endgame-won",
                &rack,
                &others,
                &format!(r#","model":"{model}","exchanges":[0,0]"#),
            )
            .unwrap();
            let before = endgame_step(handle, r#"{"ms":0}"#);
            assert!(before["stopped"].is_null(), "{before}");
            let answer = endgame_step(handle, r#"{"ms":null}"#);
            assert_eq!(answer["exact"], true, "{answer}");
            assert!(answer["stopped"].is_null(), "{answer}");
            let candidates = answer["candidates"].as_array().unwrap();
            assert!(!candidates.is_empty());
            for candidate in candidates {
                let deals = candidate["deals"].as_f64().unwrap();
                let win = candidate["win"].as_f64().unwrap();
                let won = candidate["won"].as_f64().unwrap();
                assert!((won - win * deals).abs() < 1e-9, "{candidate}");
                assert!((0.0..=deals).contains(&won), "{candidate}");
            }
            let brief = endgame_step(handle, r#"{"ms":0,"brief":true}"#);
            assert!(brief["stopped"].is_null(), "{brief}");
            page().endgame_free(handle).unwrap();
        }
    }

    #[test]
    fn shortlist_moves_survive_switching_from_sim_to_endgame_and_back() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let lexicon = "tiny-end-shortlist-switch";
        tiny_lexicon(lexicon);
        let all_tiles = [rack.as_slice(), others.as_slice()].concat();
        let mut request = serde_json::json!({
            "rack": rack,
            "board": report(&late_board(&all_tiles)),
            "lexicon": lexicon,
            "rules": "CrosswordGame",
            "scores": [0, 0],
            "turn": 0,
            "zero_turns": 0,
            "pass_turns": 0,
            "model": "random_draws",
            "exchanges": [0, 0],
            "cuts": false,
            "leave": "noleave",
            "plies": 2,
            "seed": 7,
        });
        let reference = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let full = endgame_step(reference, r#"{"ms":60000}"#);
        assert_eq!(full["exact"], true);
        let play = &full["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["play"]["action"] == "play")
            .unwrap()["play"];
        let shortlist = page().shortlist_new(&request.to_string()).unwrap();
        let ids = page()
            .shortlist_add(
                shortlist,
                &format!("[{},{PASS}]", sim_play(&play.to_string())),
            )
            .unwrap();
        request["shortlist"] = serde_json::json!(shortlist);

        let sim = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        assert_eq!(
            page().sim_change_ids(sim, &ids, SimChange::Add).unwrap(),
            [0, 0]
        );
        page().sim_free(sim).unwrap();

        let endgame = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        page().endgame_prioritize(endgame, &[ids[1]]).unwrap();
        assert!(page().endgame_prioritize(endgame, &[u32::MAX]).is_err());
        let saved = page().endgames.lock().unwrap().live[&endgame]
            .priority
            .clone();
        assert!(matches!(
            saved.unwrap().as_ref(),
            [movegen::Play::Exchange { tiles }] if tiles.is_empty()
        ));
        assert_eq!(endgame_step(endgame, r#"{"ms":0}"#)["exact"], false);
        let solved = endgame_step(endgame, r#"{"ms":60000}"#);
        assert_eq!(full["candidates"], solved["candidates"]);
        let by_id = format!(
            r#"{{"ms":0,"draws_of":{{"id":{}}},"candidates_range":[0,0]}}"#,
            ids[0]
        );
        let by_play = format!(r#"{{"ms":0,"draws_of":{play},"candidates_range":[0,0]}}"#);
        assert_eq!(
            endgame_step(endgame, &by_id),
            endgame_step(endgame, &by_play)
        );
        page().endgame_prioritize(endgame, &[]).unwrap();
        page().endgame_free(endgame).unwrap();

        request["root_ids"] = serde_json::json!([ids[0]]);
        let fixed = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let one = endgame_step(fixed, r#"{"ms":60000}"#);
        assert_eq!(one["exact"], true);
        assert_eq!(one["play"], *play);
        assert_eq!(one["candidates"].as_array().unwrap().len(), 1);
        page().endgame_free(fixed).unwrap();
        request["root_ids"] = serde_json::json!([ids[1], ids[1]]);
        let twice = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let answer = endgame_step(twice, r#"{"ms":60000}"#);
        assert_eq!(answer["candidates"].as_array().unwrap().len(), 1);
        page().endgame_free(twice).unwrap();
        request["root_ids"] = serde_json::json!([ids[0]]);
        page().endgame_free(reference).unwrap();
        let resumed = page()
            .sim_new(&sim_new_request(&request.to_string()))
            .unwrap();
        assert_eq!(
            page()
                .sim_change_ids(resumed, &ids, SimChange::Add)
                .unwrap(),
            [0, 0]
        );
        page().sim_free(resumed).unwrap();
        page().shortlist_free(shortlist).unwrap();
    }

    #[test]
    fn an_endgame_takes_a_sims_changes_to_its_moves() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let lexicon = "tiny-end-steer";
        tiny_lexicon(lexicon);
        let all_tiles = [rack.as_slice(), others.as_slice()].concat();
        let mut request = serde_json::json!({
            "rack": rack, "board": report(&late_board(&all_tiles)), "lexicon": lexicon,
            "rules": "CrosswordGame", "scores": [0, 0], "turn": 0, "zero_turns": 0,
            "pass_turns": 0, "model": "random_draws", "exchanges": [0, 0], "cuts": false,
        });
        let reference = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let full = endgame_step(reference, r#"{"ms":60000}"#);
        assert_eq!(full["exact"], true);
        let rows = full["candidates"].as_array().unwrap();
        assert!(rows.len() >= 2);
        let first = rows[0]["play"].clone();
        let change = |endgame: u32, change: SimChange| {
            report(
                &page()
                    .endgame_change(endgame, &format!("[{first}]"), change)
                    .unwrap(),
            )[0]["was"]
                .clone()
        };
        let endgame = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        assert_eq!(change(endgame, SimChange::Pause), "running");
        assert_eq!(change(endgame, SimChange::Resume), "paused");
        assert_eq!(endgame_step(endgame, r#"{"ms":60000}"#), full);
        assert_eq!(change(endgame, SimChange::Pause), "running");
        let paused = endgame_step(endgame, r#"{"ms":60000}"#);
        assert_ne!(paused["play"], first);
        let listed = paused["candidates"].as_array().unwrap();
        assert!(listed.len() == rows.len() && listed.last().unwrap()["play"] == first);
        assert_eq!(change(endgame, SimChange::Resume), "paused");
        assert_eq!(
            endgame_step(endgame, r#"{"ms":60000}"#)["candidates"],
            full["candidates"]
        );
        let shortlist = page().shortlist_new(&request.to_string()).unwrap();
        let ids = page()
            .shortlist_add(shortlist, &format!("[{}]", sim_play(&first.to_string())))
            .unwrap();
        request["shortlist"] = serde_json::json!(shortlist);
        let endgame = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        endgame_step(endgame, r#"{"ms":60000}"#);
        assert_eq!(
            page()
                .endgame_change_ids(endgame, &ids, SimChange::Remove)
                .unwrap(),
            [1]
        );
        let removed = endgame_step(endgame, r#"{"ms":0}"#);
        assert_eq!(
            removed["candidates"].as_array().unwrap().len() + 1,
            rows.len()
        );
        assert_eq!(
            page()
                .endgame_change_ids(endgame, &ids, SimChange::Add)
                .unwrap(),
            [0]
        );
        assert_eq!(
            endgame_step(endgame, r#"{"ms":60000}"#)["candidates"],
            full["candidates"]
        );
        page().endgame_free(endgame).unwrap();
        page().shortlist_free(shortlist).unwrap();
        page().endgame_free(reference).unwrap();
        let one = [S, B, D, F, G, H, I, E, S, B, D, F, G, H, I];
        request["board"] = report(&late_board(&one));
        request.as_object_mut().unwrap().remove("shortlist");
        let reference = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let full = endgame_step(reference, r#"{"ms":60000}"#);
        assert_eq!(full["exact"], true);
        assert_eq!(full["bag"], 1);
        let rows = full["candidates"].as_array().unwrap();
        assert!(rows.len() >= 2);
        let first = rows[0]["play"].clone();
        let change = |endgame: u32, change: SimChange| {
            report(
                &page()
                    .endgame_change(endgame, &format!("[{first}]"), change)
                    .unwrap(),
            )[0]["was"]
                .clone()
        };
        let endgame = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        assert_eq!(change(endgame, SimChange::Pause), "running");
        assert_eq!(change(endgame, SimChange::Resume), "paused");
        assert_eq!(endgame_step(endgame, r#"{"ms":60000}"#), full);
        assert_eq!(change(endgame, SimChange::Pause), "running");
        let paused = endgame_step(endgame, r#"{"ms":60000}"#);
        assert_ne!(paused["play"], first);
        let listed = paused["candidates"].as_array().unwrap();
        assert!(listed.len() == rows.len() && *listed.last().unwrap() == rows[0]);
        assert_eq!(change(endgame, SimChange::Remove), "paused");
        let removed = endgame_step(endgame, r#"{"ms":0}"#);
        assert_eq!(removed["candidates"].as_array().unwrap()[..], rows[1..]);
        assert_eq!(change(endgame, SimChange::Add), "absent");
        assert_eq!(
            endgame_step(endgame, r#"{"ms":60000}"#)["candidates"],
            full["candidates"]
        );
        page().endgame_free(endgame).unwrap();
        page().endgame_free(reference).unwrap();
    }

    #[test]
    fn an_empty_bags_endgame_takes_a_sims_changes_to_its_moves() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H];
        let lexicon = "tiny-end-steer-empty";
        tiny_lexicon(lexicon);
        let all_tiles = [rack.as_slice(), others.as_slice()].concat();
        let request = serde_json::json!({
            "rack": rack, "board": report(&late_board(&all_tiles)), "lexicon": lexicon,
            "rules": "CrosswordGame", "scores": [0, 0], "turn": 0, "zero_turns": 0,
            "pass_turns": 0,
        });
        let step = r#"{"ms":60000,"first_moves_ms":60000}"#;
        let reference = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        let full = endgame_step(reference, step);
        assert_eq!(full["exact"], true);
        assert_eq!(full["bag"], 0);
        let rows = full["candidates"].as_array().unwrap();
        assert!(rows.len() >= 2);
        let first = rows[0]["play"].clone();
        assert_eq!(full["play"], first);
        let change = |endgame: u32, play: &serde_json::Value, change: SimChange| {
            report(
                &page()
                    .endgame_change(endgame, &format!("[{play}]"), change)
                    .unwrap(),
            )[0]["was"]
                .clone()
        };
        // what a step answers, not how it searched (a warm table finishes
        // sooner, with a shorter line)
        let answered = |a: &serde_json::Value| {
            ["play", "value", "exact", "candidates"].map(|key| a[key].clone())
        };
        let endgame = page()
            .endgame_new(&endgame_new_request(&request.to_string()))
            .unwrap();
        assert_eq!(change(endgame, &first, SimChange::Pause), "running");
        assert_eq!(change(endgame, &first, SimChange::Resume), "paused");
        assert_eq!(endgame_step(endgame, step), full);
        assert_eq!(change(endgame, &first, SimChange::Pause), "running");
        assert_eq!(change(endgame, &first, SimChange::Pause), "paused");
        let paused = endgame_step(endgame, step);
        assert_eq!(paused["exact"], true);
        assert_eq!(paused["play"], rows[1]["play"]);
        assert_eq!(paused["value"], rows[1]["value"]);
        let listed = paused["candidates"].as_array().unwrap();
        assert_eq!(listed.len(), rows.len());
        assert_eq!(listed[..rows.len() - 1], rows[1..]);
        assert_eq!(*listed.last().unwrap(), rows[0]);
        assert_eq!(change(endgame, &first, SimChange::Resume), "paused");
        assert_eq!(answered(&endgame_step(endgame, step)), answered(&full));
        let removed = report(
            &page()
                .endgame_change(endgame, &format!("[{first}]"), SimChange::Remove)
                .unwrap(),
        );
        assert_eq!(removed[0]["was"], "running");
        let without = endgame_step(endgame, step);
        assert_eq!(without["play"], rows[1]["play"]);
        assert_eq!(without["candidates"].as_array().unwrap()[..], rows[1..]);
        assert_eq!(change(endgame, &first, SimChange::Pause), "absent");
        assert_eq!(change(endgame, &first, SimChange::Add), "absent");
        assert_eq!(answered(&endgame_step(endgame, step)), answered(&full));
        let exchange = serde_json::json!({"action": "exchange", "tiles": [B]});
        assert_eq!(change(endgame, &exchange, SimChange::Add), "absent");
        for row in rows {
            change(endgame, &row["play"], SimChange::Pause);
        }
        let held = endgame_step(endgame, step);
        assert_eq!(held["candidates"].as_array().unwrap().len(), rows.len());
        page().endgame_free(endgame).unwrap();
        page().endgame_free(reference).unwrap();
    }

    fn first_timed_bag_move(
        mut fresh: impl FnMut() -> u32,
        step: impl Fn(u32, u64) -> serde_json::Value,
    ) -> (u32, serde_json::Value) {
        for ms in 1..=60_000 {
            let handle = fresh();
            let answer = step(handle, ms);
            if answer["moves"][0].as_u64().unwrap_or(0) != 0 {
                assert_eq!(answer["moves"][0], 1, "{answer}");
                assert_eq!(answer["exact"], false, "{answer}");
                return (handle, answer);
            }
            page().endgame_free(handle).unwrap();
        }
        panic!("the timed step did not value a move");
    }

    #[test]
    fn an_endgame_uses_the_saved_order_in_a_timed_step() {
        let lexicon = "tiny-end-shortlist-order";
        tiny_lexicon(lexicon);
        let rack = [S, B, D, F, G, H, I];
        let tiles = [S, B, D, F, G, H, I, E, S, B, D, F, G, H, I];
        let request = serde_json::json!({
            "rack": rack, "board": report(&late_board(&tiles)), "lexicon": lexicon,
            "rules": "CrosswordGame", "scores": [0, 0], "turn": 0, "zero_turns": 0,
            "pass_turns": 0, "model": "random_draws",
        });
        let (endgame, short) = first_timed_bag_move(
            || {
                let shortlist = page().shortlist_new(&request.to_string()).unwrap();
                let ids = page()
                    .shortlist_add(shortlist, &format!("[{PASS}]"))
                    .unwrap();
                let mut attached = request.clone();
                attached["shortlist"] = serde_json::json!(shortlist);
                let endgame = page()
                    .endgame_new(&endgame_new_request(&attached.to_string()))
                    .unwrap();
                page().endgame_prioritize(endgame, &ids).unwrap();
                page().shortlist_free(shortlist).unwrap();
                endgame
            },
            |handle, ms| {
                let step = endgame_step_request(&serde_json::json!({"ms":ms}).to_string());
                report(&ticking(|| page().endgame_step(handle, &step)).unwrap())
            },
        );
        assert_eq!(short["candidates"][0]["play"], report(PASS), "{short}");
        assert!(endgame_step(endgame, r#"{"ms":60000}"#)["exact"] == true);
        page().endgame_free(endgame).unwrap();
    }

    #[test]
    fn a_committed_one_tile_request_requires_an_explicit_position() {
        let lexicon = "tiny-end-committed-fields";
        let rules = "CrosswordGame/spanish";
        tiny_lexicon(lexicon);
        let rack = [A, A, E, E, S, T, C];
        let unseen = [A, A, E, E, B, D, H, T];
        let tiles = rack.into_iter().chain(unseen).collect::<Vec<_>>();
        let mut request = serde_json::json!({
            "rack": rack, "board": report(&late_board_of(rules, &tiles)), "lexicon": lexicon,
            "rules": rules, "scores": [0, 0], "turn": 0, "zero_turns": 0, "pass_turns": 0,
        });
        let make =
            |req: &serde_json::Value| page().endgame_new(&endgame_new_request(&req.to_string()));
        assert!(make(&request).unwrap_err().starts_with("model:"));
        request["model"] = serde_json::json!("random_draws");
        assert!(make(&request).unwrap_err().starts_with("exchanges:"));
        request["exchanges"] = serde_json::json!([0, 0]);
        let reference = make(&request).unwrap();
        let full = endgame_step(reference, r#"{"ms":60000}"#);
        assert_eq!(full["exact"], true);
        assert_eq!(full["bag"], 1);
        let rows = full["candidates"].as_array().unwrap();
        assert!(rows.len() >= 2);
        let first = rows[0]["play"].clone();
        let change = |endgame: u32, change: SimChange| {
            report(
                &page()
                    .endgame_change(endgame, &format!("[{first}]"), change)
                    .unwrap(),
            )[0]["was"]
                .clone()
        };
        let endgame = make(&request).unwrap();
        assert_eq!(endgame_step(endgame, r#"{"ms":60000}"#), full);
        assert_eq!(change(endgame, SimChange::Pause), "running");
        let paused = endgame_step(endgame, r#"{"ms":60000}"#);
        assert_ne!(paused["play"], first);
        let listed = paused["candidates"].as_array().unwrap();
        assert_eq!(listed.last().unwrap()["play"], first, "{paused}");
        assert_eq!(change(endgame, SimChange::Resume), "paused");
        assert_eq!(
            endgame_step(endgame, r#"{"ms":60000}"#)["candidates"],
            full["candidates"]
        );
        page().endgame_free(endgame).unwrap();
        page().endgame_free(reference).unwrap();
        request["root_moves"] = serde_json::json!([report(PASS)]);
        page().endgame_free(make(&request).unwrap()).unwrap();
    }

    #[test]
    fn an_endgame_can_value_just_one_selected_root_play() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        for bag in 0..=2 {
            let others = &others[..7 + bag];
            let more = if bag == 2 {
                r#","model":"random_draws","exchanges":[0,0]"#
            } else {
                r#","model":"random_draws""#
            };
            let solve = if bag == 0 {
                r#"{"ms":60000,"first_moves_ms":60000}"#
            } else {
                r#"{"ms":60000}"#
            };
            let lexicon = format!("tiny-end-root-{bag}");
            let full = endgame_of(&lexicon, &rack, others, more).unwrap();
            let answer = endgame_step(full, solve);
            assert_eq!(answer["exact"], true, "{answer}");
            let candidates = answer["candidates"].as_array().unwrap();
            let chosen = candidates
                .iter()
                .rev()
                .find(|play| play["play"]["action"] == "play")
                .unwrap();
            assert!(candidates.len() > 1, "{answer}");
            let play = &chosen["play"];
            let root = format!(r#"{more},"root_moves":[{play}],"warm_from":{full}"#);
            let selected = endgame_of(&lexicon, &rack, others, &root).unwrap();
            let scoped = endgame_step(selected, solve);
            assert_eq!(scoped["exact"], true, "{scoped}");
            assert_eq!(scoped["play"], *play);
            assert_eq!(scoped["value"], chosen["value"]);
            assert_eq!(scoped["candidates"], serde_json::json!([chosen]));
            if bag == 2 {
                let full_rows = endgame_step(full, &format!(r#"{{"ms":0,"draws_of":{play}}}"#));
                let scoped_rows = endgame_step(selected, r#"{"ms":0,"draws_of":0}"#);
                let candidate = full_rows["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|row| row["play"] == *play)
                    .unwrap();
                assert_eq!(scoped_rows["candidates"][0]["draws"], candidate["draws"]);
            }
            page().endgame_free(selected).unwrap();
            page().endgame_free(full).unwrap();
        }
    }

    #[test]
    fn an_empty_bags_step_takes_a_priority_without_first_moves_ms() {
        let solve = |step: &str| {
            let handle =
                endgame_of("tiny-end-priority-alone", &[S, E, A, T], &[A, T, E], "").unwrap();
            let answer = endgame_step(handle, step);
            page().endgame_free(handle).unwrap();
            answer
        };
        let plain = solve(r#"{"ms":60000}"#);
        let steered = solve(r#"{"ms":60000,"priority":[{"action":"exchange","tiles":[]}]}"#);
        assert_eq!(plain["exact"], true);
        for field in ["play", "value", "win", "exact"] {
            assert_eq!(steered[field], plain[field], "{field}");
        }
    }

    #[test]
    fn an_endgame_keeps_first_move_values_between_priority_steps() {
        let handle = endgame_of("tiny-end-priority-empty", &[S, E, A, T], &[A, T, E], "").unwrap();
        let plain = endgame_step(handle, r#"{"ms":0,"first_moves_ms":60000}"#);
        let candidates = plain["candidates"].as_array().unwrap();
        assert!(candidates.len() > 1);
        let pass = serde_json::json!({"action":"exchange","tiles":[]});
        let place = &candidates
            .iter()
            .find(|row| row["play"]["action"] == "play")
            .unwrap()["play"];
        for play in [&pass, place] {
            let request = serde_json::json!({"ms":0,"first_moves_ms":0,"priority":[play]});
            let changed = report(
                &ticking(|| {
                    page().endgame_step(handle, &endgame_step_request(&request.to_string()))
                })
                .unwrap(),
            );
            for old in candidates {
                assert!(changed["candidates"].as_array().unwrap().contains(old));
            }
        }
        let solved = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(solved["exact"], true);
        for old in candidates {
            assert!(solved["candidates"].as_array().unwrap().contains(old));
        }
        page().endgame_free(handle).unwrap();
    }

    #[test]
    fn a_one_tile_step_values_the_preferred_pending_move_first() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I];
        let pass = serde_json::json!({"action":"exchange","tiles":[]});
        let no_cuts = r#","model":"random_draws","exchanges":[0,0],"cuts":false"#;
        let (handle, answer) = first_timed_bag_move(
            || endgame_of("tiny-end-priority-bag", &rack, &others, no_cuts).unwrap(),
            |handle, ms| {
                let request = endgame_step_request(
                    &serde_json::json!({"ms":ms,"priority":[pass]}).to_string(),
                );
                report(&ticking(|| page().endgame_step(handle, &request)).unwrap())
            },
        );
        assert_eq!(answer["candidates"][0]["play"], pass, "{answer}");
        let full = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(full["exact"], true);
        assert!(full["candidates"].as_array().unwrap().len() > 1);
        let reference = endgame_of("tiny-end-priority-reference", &rack, &others, no_cuts).unwrap();
        let reference_answer = endgame_step(reference, r#"{"ms":60000}"#);
        assert_eq!(full["candidates"], reference_answer["candidates"]);
        page().endgame_free(handle).unwrap();
        page().endgame_free(reference).unwrap();
    }

    #[test]
    fn an_endgame_refuses_invalid_root_plays_when_created() {
        let rack = [S, E, A, T];
        let others = [A, T, E];
        for (root, error) in [
            ("[]", "root_moves: expected at least 1 play"),
            (
                r#"[{"action":"exchange","tiles":[19]}]"#,
                "root_moves[0]: exchange is unavailable",
            ),
            (
                r#"[{"action":"play","down":false,"lane":2,"idx":5,"word":[-128,0],"score":0}]"#,
                "root_moves[0]: invalid blank tile",
            ),
            (
                r#"[{"action":"play","down":false,"lane":2,"idx":5,"word":[19,0],"score":2147483647}]"#,
                "root_moves[0]: score out of range",
            ),
        ] {
            let more = format!(r#","root_moves":{root}"#);
            let refused = endgame_of("tiny-end-root-invalid", &rack, &others, &more).unwrap_err();
            assert_eq!(refused, error);
        }
    }

    // a step refused for the answer it asks for is refused before its solve,
    // so the endgame is as it was
    #[test]
    fn a_refused_step_leaves_its_endgame_unsolved() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let handle = endgame_of("tiny-end-refused-step", &rack, &others, "").unwrap();
        let refused = ticking(|| {
            page().endgame_step(
                handle,
                &endgame_step_request(r#"{"ms":60000,"draws_range":[0,1]}"#),
            )
        })
        .unwrap_err();
        assert_eq!(
            refused,
            "draws_range: it pages draws_of's rows, so give draws_of"
        );
        let unsolved = endgame_step(handle, r#"{"ms":0}"#);
        assert_eq!(unsolved["exact"], false, "{unsolved}");
        assert_eq!(
            endgame_step(handle, r#"{"ms":0,"brief":true,"candidates_range":[0,1]}"#),
            endgame_step(handle, r#"{"ms":0,"candidates_range":[0,1]}"#)
        );
        assert_eq!(endgame_step(handle, r#"{"ms":60000}"#)["exact"], true);
        page().endgame_free(handle).unwrap();
    }

    // an empty bag asked for every first move's value: each exact, best first,
    // the first the answer's play and value, none worth more; with tiles in
    // the bag the asking is refused (candidates hold them already)
    #[test]
    fn an_endgame_values_every_first_move_when_asked() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let handle = endgame_of("tiny-end-first", &rack, &others, "").unwrap();
        let plain = endgame_step(handle, r#"{"ms":60000}"#);
        assert!(plain.get("candidates").is_none(), "{plain}");
        let answer = endgame_step(handle, r#"{"ms":0,"first_moves_ms":60000}"#);
        let candidates = answer["candidates"].as_array().unwrap();
        assert!(candidates.len() > 1, "{answer}");
        assert_eq!(candidates[0]["value"], answer["value"]);
        assert!(candidates.iter().all(|c| c["exact"] == true), "{answer}");
        let best = answer["value"].as_f64().unwrap();
        assert!(
            candidates
                .iter()
                .all(|c| c["value"].as_f64().unwrap() <= best),
            "{answer}"
        );
        for pair in candidates.windows(2) {
            assert!(pair[0]["value"].as_f64() >= pair[1]["value"].as_f64());
        }
        let bag = endgame_of(
            "tiny-end-first-bag",
            &[S, E, A, T, C, A, T],
            &[A, T, E, S, E, A, T, E],
            r#","model":"random_draws""#,
        )
        .unwrap();
        assert!(
            page()
                .endgame_step(bag, &endgame_step_request(r#"{"ms":0,"first_moves_ms":1}"#))
                .is_err()
        );
    }

    // an empty bag: the other side holds the tiles unseen, and the answer is
    // wolges's own solve of the position, its line played from its first move
    #[test]
    fn an_endgame_answers_as_wolges_solves_it() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let handle = endgame_of("tiny-end-solve", &rack, &others, "").unwrap();
        // read before any step: nothing solved, the shape already whole
        let before = endgame_step(handle, r#"{"ms":0}"#);
        assert_eq!(
            before,
            serde_json::json!({"bag": 0, "steps": 0, "nodes": 0, "exact": false,
                "play": null, "spread": 0.0, "depth": 0, "line": [],
                "stopped": null})
        );
        let answer = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(answer["bag"], 0);
        assert_eq!(answer["steps"], 1);
        assert!(answer["nodes"].as_u64().unwrap() > 0, "{answer}");
        assert_eq!(answer["exact"], true);
        assert_eq!(answer["play"], answer["line"][0]["play"]);
        assert_eq!(answer["value"], answer["line"][0]["value"]);
        assert_eq!(answer["spread"], answer["value"]);

        // wolges's solver on the same position
        let Tables {
            kwg, game_config, ..
        } = page()
            .tables("tiny-end-solve", "noleave", "CrosswordGame")
            .unwrap();
        let mut kibitzer = kibitzer::Kibitzer::new();
        let board = serde_json::from_str::<Vec<Vec<i8>>>(&late_board(
            &rack.iter().chain(&others).copied().collect::<Vec<_>>(),
        ))
        .unwrap();
        kibitzer.prepare(&game_config, &rack, &board).unwrap();
        let vocab = movegen::Vocab::bare(&kwg.kwg);
        let mut solver =
            endgame::EndgameSolver::<kwg::Node24, kwg::Node24, true, Movegen>::with_generator(
                &game_config,
                &vocab,
                kwg.kwg.run_letters(),
                movegen::KurniaMoveGenerator::try_new(&game_config).unwrap(),
            )
            .unwrap();
        let mut sorted = rack.to_vec();
        sorted.sort_unstable();
        solver.init(&kibitzer.board_tiles, [&sorted, &others]);
        let value = solver.solve(0, &mut None).unwrap();
        assert_eq!(answer["value"].as_f64().unwrap(), points(value));

        // an exact answer stays: a later step solves nothing, and ms 0 reads
        // it
        assert_eq!(endgame_step(handle, r#"{"ms":1000}"#), answer);
        assert_eq!(endgame_step(handle, r#"{"ms":0}"#), answer);
        // an endgame keeps its own graph: one made before its lexicon is
        // evicted solves after it as the first did
        let again = endgame_of("tiny-end-solve", &rack, &others, "").unwrap();
        assert!(page().evict_kwg("tiny-end-solve").unwrap());
        assert_eq!(endgame_step(again, r#"{"ms":60000}"#), answer);
        page().endgame_free(again).unwrap();
        page().endgame_free(handle).unwrap();
        for err in [
            page()
                .endgame_step(handle, &endgame_step_request(r#"{"ms":1}"#))
                .unwrap_err(),
            page().endgame_free(handle).unwrap_err(),
        ] {
            assert!(err.contains("freed"), "{err}");
        }
    }

    // prune_pays for one use answers as sim_new chooses, on an early board
    // (its own graph), one of a bag of about 15, and a late one (both a graph
    // pruned for it); none is refused
    #[test]
    fn prune_pays_for_one_use_as_a_sim_chooses() {
        const N: u8 = 14; // english tiles, in the alphabet's order
        const O: u8 = 15; // english tiles, in the alphabet's order
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        let mid = (racks.iter().copied())
            .chain([E, E, E, E, E, A, A, A, A, N])
            .chain([I; 6])
            .chain([O; 6])
            .collect::<Vec<_>>();
        for (board, late) in [
            (cat_board(), false),
            (late_board(&mid), true),
            (late_board(&racks), true),
        ] {
            let sim = sim_of("tiny-prune-pays", &board, "");
            // the graph is made in the first step
            step(sim, r#"{"iterations":0,"prune":false}"#);
            let own = page().kwgs.read().unwrap()["tiny-prune-pays"].clone();
            let pruned = !std::sync::Arc::ptr_eq(&page().sims.lock().unwrap().live[&sim].kwg, &own);
            page().sim_free(sim).unwrap();
            let req = |uses: u64| {
                page().prune_pays(&format!(
                    r#"{{"rules":"CrosswordGame","board":{board},"uses":{uses}}}"#
                ))
            };
            assert_eq!(pruned, late);
            assert_eq!(req(1), Ok(late));
            assert_eq!(req(0), req(1));
        }
        page().forget_late_kwg("tiny-prune-pays").unwrap();
    }

    // build_kbwg's bytes, precached as a kbwg and given with pruned: true,
    // answer an endgame and a sim (classic and jumbled) as the lexicon whole
    // does, pruned by endgame_new and sim_new; a cap with no room refuses the
    // bytes, out of memory
    #[test]
    fn a_board_pruned_ahead_answers_as_one_pruned_by_the_request() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        for (rules, jumbled) in [("CrosswordGame", false), ("WordSmog", true)] {
            let lexicon = format!("tiny-ahead-{rules}");
            tiny_lexicon_for(&lexicon, jumbled);
            let board = late_board_of(rules, &racks);
            let build = format!(r#"{{"lexicon":"{lexicon}","rules":"{rules}","board":{board}"#);
            let bytes = page()
                .build_kbwg(&format!(r#"{build},"max_memory_mb":null}}"#))
                .unwrap();
            let pruned_key = format!("{lexicon}-pruned");
            let graph = Kwg::from_reader::<kwg::Node24>(bytes.len(), |at, piece| {
                piece.copy_from_slice(&bytes[at..at + piece.len()])
            })
            .unwrap();
            page()
                .kwgs
                .write()
                .unwrap()
                .insert(pruned_key.clone(), CachedKwg::new(graph).into());
            let new = |lexicon: &str, more: &str| {
                page().endgame_new(&endgame_new_request(&format!(
                        r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","rules":"{rules}","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{more}}}"#
                    )))
                .unwrap()
            };
            let answer = |handle| {
                let answer = endgame_step(handle, r#"{"ms":60000}"#);
                page().endgame_free(handle).unwrap();
                answer
            };
            let whole = answer(new(&lexicon, ""));
            assert_eq!(
                answer(new(&pruned_key, r#","pruned":true"#)),
                whole,
                "{rules}"
            );
            let sim = |lexicon: &str, more: &str| {
                let sim = page().sim_new(&sim_new_request(&format!(
                    r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"seed":7,"plies":2{more}}}"#
                )))
                .unwrap();
                sim_add(sim, &format!("[{PASS}]")).unwrap();
                let answer = step(sim, r#"{"iterations":8,"prune":false}"#);
                page().sim_free(sim).unwrap();
                answer
            };
            assert_eq!(
                sim(&pruned_key, r#","pruned":true"#),
                sim(&lexicon, ""),
                "{rules}"
            );
            let refused = holding(1 << 20, 0, || {
                page().build_kbwg(&format!(r#"{build},"max_memory_mb":1}}"#))
            });
            assert_eq!(refused, Err(OUT_OF_MEMORY.to_string()), "{rules}");
            let none = page().build_kbwg(&format!(r#"{build},"max_memory_mb":0}}"#));
            assert_eq!(none, Err(OUT_OF_MEMORY.to_string()), "{rules}");
        }
    }

    // the same on the super board and under jumbled rules, on a graph of the
    // words' alphagrams: the answer is wolges's own solve of each
    #[test]
    fn an_endgame_answers_as_wolges_solves_it_on_super_and_jumbled_rules() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        for (rules, jumbled) in [("CrosswordGameSuper", false), ("WordSmog", true)] {
            let lexicon = format!("tiny-end-{rules}");
            tiny_lexicon_for(&lexicon, jumbled);
            let board = late_board_of(rules, &racks);
            let handle = page().endgame_new(&endgame_new_request(&format!(
                    r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","rules":"{rules}","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0}}"#
                )))
            .unwrap();
            let answer = endgame_step(handle, r#"{"ms":60000}"#);
            assert_eq!(answer["exact"], true, "{rules}");
            assert_eq!(answer["play"], answer["line"][0]["play"], "{rules}");

            let Tables {
                kwg, game_config, ..
            } = page().tables(&lexicon, "noleave", rules).unwrap();
            let mut kibitzer = kibitzer::Kibitzer::new();
            let board = serde_json::from_str::<Vec<Vec<i8>>>(&board).unwrap();
            kibitzer.prepare(&game_config, &rack, &board).unwrap();
            let vocab = movegen::Vocab::bare(&kwg.kwg);
            let mut solver =
                endgame::EndgameSolver::<kwg::Node24, kwg::Node24, true, Movegen>::with_generator(
                    &game_config,
                    &vocab,
                    kwg.kwg.run_letters(),
                    movegen::KurniaMoveGenerator::try_new(&game_config).unwrap(),
                )
                .unwrap();
            let mut sorted = rack.to_vec();
            sorted.sort_unstable();
            solver.init(&kibitzer.board_tiles, [&sorted, &others]);
            let value = solver.solve(0, &mut None).unwrap();
            assert_eq!(answer["value"].as_f64().unwrap(), points(value), "{rules}");
            page().endgame_free(handle).unwrap();
        }
    }

    // one tile in the bag: each tile it may be, weighed by how many of it are
    // unseen; the value is their weighted mean, the win their weighted share
    #[test]
    fn an_endgame_with_a_tile_in_the_bag_weighs_each_tile() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I];
        let handle =
            endgame_of("tiny-end-bag", &rack, &others, r#","model":"random_draws""#).unwrap();
        // read before any step: no depth searched, nothing to play, no gain,
        // and no win
        let before = endgame_step(handle, r#"{"ms":0}"#);
        assert_eq!(
            before,
            serde_json::json!({"bag": 1, "steps": 0, "nodes": 0, "exact": false,
                "play": null, "spread": 0.0, "depth": 0, "candidates": [],
                "endgames": 0, "depth_in_progress": null,
                "stopped": null})
        );
        let answer = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(answer["bag"], 1);
        assert_eq!(answer["exact"], true);
        // the endgames it searched and their nodes, and every move of its last
        // pass valued
        assert!(answer["endgames"].as_u64().unwrap() > 0, "{answer}");
        assert!(answer["nodes"].as_u64().unwrap() > 0, "{answer}");
        let moves = answer["moves"].as_array().unwrap();
        assert!(
            moves[1].as_u64().unwrap() > 0 && moves[0] == moves[1],
            "{answer}"
        );
        assert!(answer["depth"].as_i64().unwrap() >= 1, "{answer}");
        assert!(answer["play"].is_object(), "{answer}");
        let candidates = answer["candidates"].as_array().unwrap();
        assert!(!candidates.is_empty(), "{answer}");
        assert_eq!(candidates[0]["play"], answer["play"]);
        assert_eq!(candidates[0]["value"], answer["value"]);
        assert_eq!(candidates[0]["win"], answer["win"]);
        assert_eq!(candidates[0]["exact"], true, "{answer}");
        assert!(
            candidates
                .iter()
                .all(|candidate| candidate["deals"] == others.len()),
            "{answer}"
        );
        let drawn = endgame_step(handle, r#"{"ms":0,"draws_of":0}"#);
        let draws = drawn["candidates"][0]["draws"].as_array().unwrap();
        assert_eq!(drawn["candidates"][0]["draws_total"], draws.len());
        assert!(
            draws
                .iter()
                .all(|d| d["tiles"].as_array().unwrap().len() == 1)
        );
        let count = |t: &serde_json::Value| t["count"].as_f64().unwrap();
        let value = |t: &serde_json::Value| t["value"].as_f64().unwrap();
        let total = draws.iter().map(count).sum::<f64>();
        assert_eq!(total, others.len() as f64);
        let mean = draws.iter().map(|t| count(t) * value(t)).sum::<f64>() / total;
        assert!(
            (answer["value"].as_f64().unwrap() - mean).abs() < 0.001,
            "{answer}"
        );
        let won = draws
            .iter()
            .map(|t| count(t) * t["win"].as_f64().unwrap())
            .sum::<f64>()
            / total;
        assert!(
            (answer["win"].as_f64().unwrap() - won).abs() < 1e-6,
            "{answer}"
        );
        let paged = endgame_step(handle, r#"{"ms":0,"draws_of":0,"draws_range":[1,2]}"#);
        assert_eq!(paged["candidates"][0]["draws"][0], draws[1]);
        page().endgame_free(handle).unwrap();
        let empty = endgame_of("tiny-end-bag", &[S, E, A, T], &[A, T, E], "").unwrap();
        let plain = endgame_step(empty, r#"{"ms":60000}"#);
        assert_eq!(endgame_step(empty, r#"{"ms":0,"draws_of":0}"#), plain);
        assert_eq!(
            endgame_step(empty, r#"{"ms":0,"brief":true,"draws_of":0}"#),
            endgame_step(empty, r#"{"ms":0,"brief":true}"#)
        );
        page().endgame_free(empty).unwrap();
    }

    // tiles known to be on the opponent's rack, with a tile in the bag: the
    // bag never holds them, so each play keeps its draws but those of a known
    // tile, as they were, and its value is their weighted mean; known tiles
    // not all among the tiles unseen, or more than the opponent's rack holds,
    // are refused, and an empty bag does not read them
    #[test]
    fn a_pre_endgame_keeps_the_known_tiles_on_the_opponents_rack() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I];
        let more = |known: &str| {
            format!(r#","model":"random_draws","exchanges":[0,0],"cuts":false{known}"#)
        };
        let solve = |known: &str| {
            let handle = endgame_of("tiny-end-known", &rack, &others, &more(known)).unwrap();
            let mut answer = endgame_step(handle, r#"{"ms":60000}"#);
            assert_eq!(answer["exact"], true, "{answer}");
            answer["candidates"] = serde_json::Value::Array(with_draws(handle, &answer));
            page().endgame_free(handle).unwrap();
            answer
        };
        let blind = solve("");
        let knowing = solve(&format!(r#","known":[{E}]"#));
        // a candidate's draws in one order, those of an E left out when asked
        let draws = |candidate: &serde_json::Value, but_e: bool| {
            let mut rows = (candidate["draws"].as_array().unwrap().iter())
                .filter(|row| !but_e || row["tiles"] != serde_json::json!([E]))
                .map(|row| row.to_string())
                .collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        };
        let before = blind["candidates"].as_array().unwrap();
        let after = knowing["candidates"].as_array().unwrap();
        assert_eq!(after.len(), before.len(), "{knowing}");
        let mut changed = false;
        for candidate in after {
            let was = (before.iter())
                .find(|was| was["play"] == candidate["play"])
                .unwrap();
            assert_eq!(draws(candidate, false), draws(was, true), "{candidate}");
            let rows = candidate["draws"].as_array().unwrap();
            let count = |row: &serde_json::Value| row["count"].as_f64().unwrap();
            let total = rows.iter().map(count).sum::<f64>();
            let mean = (rows.iter())
                .map(|row| count(row) * row["value"].as_f64().unwrap())
                .sum::<f64>()
                / total;
            let value = candidate["value"].as_f64().unwrap();
            assert!((value - mean).abs() < 0.001, "{candidate}");
            changed |= (value - was["value"].as_f64().unwrap()).abs() >= 0.001;
        }
        assert!(changed, "{blind} {knowing}");
        for (known, refused) in [
            (
                format!("[{A}]"),
                format!("known: [{A}] are not all among the tiles unseen"),
            ),
            (
                format!("[{E},{E}]"),
                format!("known: [{E}, {E}] are not all among the tiles unseen"),
            ),
            (
                format!("{others:?}"),
                format!(
                    "known: {} tiles, but the opponent's rack holds {}",
                    others.len(),
                    rack.len()
                ),
            ),
        ] {
            let asked = more(&format!(r#","known":{known}"#));
            let err = endgame_of("tiny-end-known", &rack, &others, &asked).unwrap_err();
            assert_eq!(err, refused);
        }
        let empty = endgame_of(
            "tiny-end-known",
            &[S, E, A, T],
            &[A, T, E],
            &format!(r#","known":[{S}]"#),
        );
        page().endgame_free(empty.unwrap()).unwrap();
    }

    // a range of the candidates reads the whole answer's from the first to
    // before the second, the rest of it the same, with the count of all; a
    // draws_of within the range comes with it; brief gives the range too
    #[test]
    fn a_range_of_candidates_reads_that_slice_of_the_whole() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let more = r#","model":"random_draws","exchanges":[0,0]"#;
        let handle = endgame_of("tiny-end-pages", &rack, &others, more).unwrap();
        let whole = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(whole["exact"], true, "{whole}");
        let all = whole["candidates"].as_array().unwrap();
        let n = all.len();
        assert!(n >= 3, "{whole}");
        for [from, to] in [
            [0, n],
            [0, 1],
            [1, 3],
            [n - 1, n + 5],
            [n + 2, n + 9],
            [2, 1],
        ] {
            let part = endgame_step(
                handle,
                &format!(r#"{{"ms":0,"candidates_range":[{from},{to}]}}"#),
            );
            let (from, to) = (from.min(n), to.min(n).max(from.min(n)));
            assert_eq!(part["candidates"].as_array().unwrap()[..], all[from..to]);
            assert_eq!(part["candidates_total"], n);
            let mut rest = part.as_object().unwrap().clone();
            rest.remove("candidates");
            rest.remove("candidates_total");
            let mut whole_rest = whole.as_object().unwrap().clone();
            whole_rest.remove("candidates");
            assert_eq!(rest, whole_rest);
        }
        let one = endgame_step(handle, r#"{"ms":0,"draws_of":1}"#);
        let paged = endgame_step(handle, r#"{"ms":0,"draws_of":1,"candidates_range":[1,2]}"#);
        assert_eq!(paged["candidates"][0], one["candidates"][1]);
        assert!(paged["candidates"][0]["draws"].is_array(), "{paged}");
        assert!(paged.get("drawn").is_none(), "{paged}");
        // a draws_of outside the range comes as drawn, with its index
        let first = endgame_step(handle, r#"{"ms":0,"draws_of":0}"#);
        let outside = endgame_step(handle, r#"{"ms":0,"draws_of":0,"candidates_range":[1,2]}"#);
        let mut drawn = outside["drawn"].clone();
        assert_eq!(
            drawn.as_object_mut().unwrap().remove("index"),
            Some(0.into())
        );
        assert_eq!(drawn, first["candidates"][0]);
        assert!(drawn["draws"].is_array(), "{outside}");
        assert_eq!(outside["candidates"][0], all[1]);
        // an empty range lists none, the one draws_of names still drawn
        let none = endgame_step(
            handle,
            r#"{"ms":0,"draws_of":1,"draws_range":[0,1],"candidates_range":[0,0]}"#,
        );
        assert_eq!(none["candidates"], serde_json::json!([]));
        assert_eq!(none["candidates_total"], n);
        assert_eq!(none["drawn"]["index"], 1);
        assert_eq!(none["drawn"]["draws"].as_array().unwrap().len(), 1);
        assert!(
            none["drawn"]["draws_total"].as_u64().unwrap() >= 1,
            "{none}"
        );
        // the whole answer as it was, after the pages
        assert_eq!(endgame_step(handle, r#"{"ms":0}"#), whole);
        assert_eq!(
            endgame_step(handle, r#"{"ms":0,"brief":true,"candidates_range":[0,1]}"#),
            endgame_step(handle, r#"{"ms":0,"candidates_range":[0,1]}"#)
        );
        page().endgame_free(handle).unwrap();
    }

    // draws_of a candidate's play reads as draws_of its index, the candidate
    // in the range asked or not; a play no candidate has is refused, named
    #[test]
    fn draws_of_a_play_reads_as_draws_of_its_index() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let more = r#","model":"random_draws","exchanges":[0,0]"#;
        let handle = endgame_of("tiny-end-by-play", &rack, &others, more).unwrap();
        let whole = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(whole["exact"], true, "{whole}");
        let all = whole["candidates"].as_array().unwrap();
        let n = all.len();
        assert!(n >= 3, "{whole}");
        for i in [0, 1, n - 1] {
            let play = &all[i]["play"];
            for more in [
                "",
                r#","candidates_range":[0,1]"#,
                r#","candidates_range":[1,3]"#,
                r#","draws_range":[0,1]"#,
            ] {
                let by_index = endgame_step(handle, &format!(r#"{{"ms":0,"draws_of":{i}{more}}}"#));
                let by_play =
                    endgame_step(handle, &format!(r#"{{"ms":0,"draws_of":{play}{more}}}"#));
                assert_eq!(by_play, by_index, "{i}{more}");
            }
        }
        // outside the range, the play's candidate comes as drawn
        let last = &all[n - 1]["play"];
        let outside = endgame_step(
            handle,
            &format!(r#"{{"ms":0,"draws_of":{last},"candidates_range":[0,1]}}"#),
        );
        assert_eq!(outside["drawn"]["index"], n - 1);
        assert!(outside["drawn"]["draws"].is_array(), "{outside}");
        // as the page reads it: no candidates, the play's drawn
        let part = endgame_step(
            handle,
            &format!(
                r#"{{"ms":0,"draws_of":{last},"draws_range":[0,1],"candidates_range":[0,0]}}"#
            ),
        );
        assert_eq!(part["candidates"], serde_json::json!([]));
        assert_eq!(part["drawn"]["index"], n - 1);
        assert_eq!(part["drawn"]["draws"].as_array().unwrap().len(), 1);
        let none = endgame_step_request(&format!(
            r#"{{"ms":0,"draws_of":{{"action":"exchange","tiles":[{J}]}}}}"#
        ));
        let refused = page().endgame_step(handle, &none).unwrap_err();
        assert!(
            refused.contains(r#"{"action":"exchange","tiles":[10]}"#),
            "{refused}"
        );
        page().endgame_free(handle).unwrap();
    }

    // two tiles in the bag with estimates asked for, and no limit: the answer
    // the steps end on is the one without them, every candidate exact; one
    // tile in the bag then searches as two do, and an empty bag ignores it
    #[test]
    fn an_endgame_asked_for_estimates_ends_as_one_without() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let solve = |more: &str| {
            let more = format!(r#","model":"random_draws","exchanges":[0,0]{more}"#);
            let handle = endgame_of("tiny-end-estimates", &rack, &others, &more).unwrap();
            let answer = endgame_step(handle, r#"{"ms":60000}"#);
            page().endgame_free(handle).unwrap();
            answer
        };
        let plain = solve("");
        let estimated = solve(r#","estimates":true"#);
        assert_eq!(estimated["exact"], true, "{estimated}");
        let one = endgame_of(
            "tiny-end-estimates",
            &rack,
            &others[1..],
            r#","model":"random_draws","exchanges":[0,0],"estimates":true"#,
        )
        .unwrap();
        let answer = endgame_step(one, r#"{"ms":60000}"#);
        assert_eq!(
            (answer["bag"].clone(), answer["exact"].clone()),
            (1.into(), true.into())
        );
        page().endgame_free(one).unwrap();
        for field in ["play", "value", "win", "draws", "candidates"] {
            assert_eq!(estimated[field], plain[field], "{field}");
        }
        let empty = endgame_of(
            "tiny-end-estimates",
            &[S, E, A, T],
            &[A, T, E],
            r#","estimates":true"#,
        );
        let empty = empty.unwrap();
        assert_eq!(endgame_step(empty, r#"{"ms":60000}"#)["exact"], true);
        page().endgame_free(empty).unwrap();
    }

    #[test]
    fn an_endgame_asked_for_cuts_answers_as_one_without() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let solve = |more: &str| {
            let more = format!(r#","model":"random_draws","exchanges":[0,0]{more}"#);
            let handle = endgame_of("tiny-end-cuts", &rack, &others, &more).unwrap();
            let answer = endgame_step(handle, r#"{"ms":60000}"#);
            page().endgame_free(handle).unwrap();
            answer
        };
        let plain = solve("");
        let cut = solve(r#","cuts":true"#);
        let whole = solve(r#","cuts":false"#);
        let null = solve(r#","cuts":null"#);
        for field in ["play", "value", "win"] {
            assert_eq!(cut[field], plain[field], "{field}");
            assert_eq!(whole[field], plain[field], "{field}");
        }
        let cut_values = |answer: &serde_json::Value| {
            (answer["candidates"].as_array().unwrap().iter())
                .filter(|candidate| candidate["cut"] == true)
                .map(|candidate| candidate["value"].is_null())
                .collect::<Vec<_>>()
        };
        assert!(cut_values(&whole).is_empty());
        for answer in [&plain, &null, &cut] {
            let cut_rows = cut_values(answer);
            assert!(!cut_rows.is_empty() && cut_rows.iter().all(|&null| null));
        }
        let empty = endgame_of(
            "tiny-end-cuts",
            &[S, E, A, T],
            &[A, T, E],
            r#","cuts":true"#,
        );
        let empty = empty.unwrap();
        assert_eq!(endgame_step(empty, r#"{"ms":60000}"#)["exact"], true);
        page().endgame_free(empty).unwrap();
    }

    // two tiles in the bag searched in two parts (a page's two workers): each
    // part says it is one, and each candidate's draws from both are the whole
    // search's; an empty bag ignores a part
    #[test]
    fn an_endgame_in_parts_draws_what_the_whole_does() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let solve = |part: &str| {
            let more = format!(r#","model":"random_draws","exchanges":[0,0]{part}"#);
            let handle = endgame_of("tiny-end-parts", &rack, &others, &more).unwrap();
            let mut answer = endgame_step(handle, r#"{"ms":60000}"#);
            answer["candidates"] = serde_json::Value::Array(with_draws(handle, &answer));
            page().endgame_free(handle).unwrap();
            answer
        };
        let whole = solve("");
        assert!(whole.get("part").is_none(), "{whole}");
        let parts = [solve(r#","part":[0,2]"#), solve(r#","part":[1,2]"#)];
        assert_eq!(parts[0]["part"], serde_json::json!([0, 2]));
        assert_eq!(parts[1]["part"], serde_json::json!([1, 2]));
        let mut merged = std::collections::BTreeMap::<String, Vec<String>>::new();
        for part in &parts {
            assert_eq!(part["exact"], true, "{part}");
            for candidate in part["candidates"].as_array().unwrap() {
                let at = merged.entry(candidate["play"].to_string()).or_default();
                for draw in candidate["draws"].as_array().unwrap() {
                    at.push(draw.to_string());
                }
            }
        }
        let candidates = whole["candidates"].as_array().unwrap();
        assert_eq!(merged.len(), candidates.len(), "{whole}");
        for candidate in candidates {
            let mut want = (candidate["draws"].as_array().unwrap().iter())
                .map(|draw| draw.to_string())
                .collect::<Vec<_>>();
            let mut got = merged.remove(&candidate["play"].to_string()).unwrap();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "{candidate}");
        }
        let empty = endgame_of(
            "tiny-end-parts",
            &[S, E, A, T],
            &[A, T, E],
            r#","part":[0,2]"#,
        );
        let empty = empty.unwrap();
        assert_eq!(endgame_step(empty, r#"{"ms":60000}"#)["exact"], true);
        page().endgame_free(empty).unwrap();
        // a part past the last is refused with wolges's message, unquoted
        let more = r#","model":"random_draws","exchanges":[0,0],"part":[2,2]"#;
        assert_eq!(
            endgame_of("tiny-end-parts", &rack, &others, more).unwrap_err(),
            "part: k below n, found 2 of 2"
        );
    }

    // endgame_bag_orders: each play's class lists its grouped bag orders once,
    // their counts summing to bag_orders, the orders a play wins (a tie half)
    // being bag_orders_won where its win is the share of orders it wins (the
    // determinized and reply models), and a page is the whole list's part;
    // endgame_line of a play's first order ends as its result says
    #[test]
    fn an_endgames_bag_orders_list_each_grouped_order_once() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        for model in ["determinized", "adversarial", "cooperative"] {
            let more = format!(r#","model":"{model}","exchanges":[0,0],"cuts":false"#);
            let handle = endgame_of("tiny-end-bag2", &rack, &others, &more).unwrap();
            let answer = endgame_step(handle, r#"{"ms":null}"#);
            let candidates = answer["candidates"].as_array().unwrap();
            let plays = (0..candidates.len()).collect::<Vec<_>>();
            let asked = |plays: &[usize], from: usize, count: Option<usize>| {
                let count = count.map_or("null".to_string(), |count| count.to_string());
                let req =
                    format!(r#"{{"plays":{plays:?},"from":{from},"count":{count},"ms":null}}"#);
                report(&page().endgame_bag_orders(handle, &req).unwrap())
            };
            let all = asked(&plays, 0, None);
            let classes = all["classes"].as_array().unwrap();
            for (i, played) in all["plays"].as_array().unwrap().iter().enumerate() {
                assert_eq!(played["index"], i);
                let class = (classes.iter())
                    .find(|class| class["tiles"] == played["tiles"])
                    .unwrap();
                let orders = class["orders"].as_array().unwrap();
                let results = played["results"].as_str().unwrap().as_bytes();
                assert_eq!(orders.len(), class["total"].as_u64().unwrap() as usize);
                assert_eq!(results.len(), orders.len(), "{model} {i}");
                assert_eq!(played["margins"].as_array().unwrap().len(), orders.len());
                let (mut counted, mut won) = (0, 0.0);
                for (order, &result) in orders.iter().zip(results) {
                    let count = order["count"].as_u64().unwrap();
                    counted += count;
                    won += match result {
                        b'W' => count as f64,
                        b'T' => count as f64 / 2.0,
                        _ => 0.0,
                    };
                }
                let candidate = &candidates[i];
                assert_eq!(counted, candidate["bag_orders"].as_u64().unwrap());
                let listed = candidate["bag_orders_won"].as_f64().unwrap();
                assert!((won - listed).abs() < 1e-9, "{model} {i}: {won} {listed}");
                // under a reply model each model's results too, and its orders
                // won (a tie half) as the candidate says, exactly
                if model != "determinized" {
                    for name in ["adversarial", "cooperative"] {
                        let field = |what: &str| played[format!("{what}_{name}")].clone();
                        let results = field("results").as_str().unwrap().as_bytes().to_vec();
                        assert_eq!(results.len(), orders.len(), "{model} {i} {name}");
                        let margins = field("margins").as_array().unwrap().len();
                        assert_eq!(margins, orders.len(), "{model} {i} {name}");
                        let won = (orders.iter().zip(&results))
                            .map(|(order, &result)| {
                                let count = order["count"].as_u64().unwrap() as f64;
                                match result {
                                    b'W' => count,
                                    b'T' => count / 2.0,
                                    _ => 0.0,
                                }
                            })
                            .sum::<f64>();
                        let listed = candidate[format!("bag_orders_won_{name}")].as_f64();
                        assert_eq!(listed, Some(won), "{model} {i} {name}");
                    }
                }
                // the first order's line
                let order = (orders[0]["groups"].as_array().unwrap().iter())
                    .flat_map(|group| group.as_array().unwrap().clone())
                    .collect::<Vec<_>>();
                let req = serde_json::json!({
                    "play": candidate["play"],
                    "order": order,
                    "ms": null,
                });
                let line = page().endgame_line(handle, &req.to_string());
                let line = report(&line.unwrap());
                let outcome = match results[0] {
                    b'W' => "win",
                    b'T' => "draw",
                    _ => "loss",
                };
                assert_eq!(line["outcome"], outcome, "{model} {i}");
            }
            // its fields in the frozen order, and a request's field missing or
            // of another type refused as serde_json refuses one
            let raw = page()
                .endgame_bag_orders(handle, r#"{"plays":[0],"from":0,"count":1,"ms":null}"#)
                .unwrap();
            for shape in [
                r#"{"classes":[{"tiles":"#,
                r#","total":"#,
                r#","orders":[{"groups":[["#,
                r#"],"count":"#,
                r#"]}],"plays":[{"index":0,"tiles":"#,
                r#","results":""#,
                r#"","margins":["#,
                r#"]}],"stopped":null}"#,
            ] {
                assert!(raw.contains(shape), "{raw}");
            }
            // a page of the first play's
            let part = asked(&[0], 1, Some(1));
            let whole = all["plays"][0]["results"].as_str().unwrap();
            assert_eq!(part["plays"][0]["results"], whole[1..2]);
            let class = &part["classes"][0];
            let listed = (classes.iter())
                .find(|listed| listed["tiles"] == class["tiles"])
                .unwrap();
            assert_eq!(class["orders"][0], listed["orders"][1]);
            page().endgame_free(handle).unwrap();
        }
    }

    // endgame_bag_orders walks within the ms asked: past it, the orders not
    // yet walked read "?" (margin 0) and the answer says stopped; asked again
    // with none, the walk goes on to every order, as a walk never stopped
    // gives. A reply model's own results read so too
    #[test]
    fn an_endgames_bag_orders_stop_at_the_time_asked_and_go_on() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        for (model, named) in [("determinized", ""), ("adversarial", "_adversarial")] {
            let more = format!(r#","model":"{model}","exchanges":[0,0],"cuts":false"#);
            let asked = |handle: u32, ms: &str| {
                let req = format!(r#"{{"plays":[0],"from":0,"count":null,"ms":{ms}}}"#);
                report(&page().endgame_bag_orders(handle, &req).unwrap())
            };
            // a step stopped once its moves are listed, so that the walk
            // searches its lines itself
            let begun = |handle: u32| {
                make_graph(handle);
                let req = endgame_step_request(r#"{"ms":2}"#);
                ticking(|| page().endgame_step(handle, &req)).unwrap();
            };
            let whole = endgame_of("tiny-end-bag2", &rack, &others, &more).unwrap();
            begun(whole);
            let all = asked(whole, "null");
            assert!(all["stopped"].is_null(), "{all}");
            let handle = endgame_of("tiny-end-bag2", &rack, &others, &more).unwrap();
            begun(handle);
            let part = ticking(|| asked(handle, "1"));
            assert_eq!(part["stopped"], "time", "{part}");
            let played = &part["plays"][0];
            let results = played[format!("results{named}")].as_str().unwrap();
            assert!(results.contains('?'), "{part}");
            let margins = played[format!("margins{named}")].as_array().unwrap();
            for (result, margin) in results.chars().zip(margins) {
                assert!(result != '?' || margin == 0.0, "{part}");
            }
            let rest = asked(handle, "null");
            assert!(rest["stopped"].is_null(), "{rest}");
            assert_eq!(rest["plays"], all["plays"]);
            page().endgame_free(whole).unwrap();
            page().endgame_free(handle).unwrap();
        }
    }

    // an endgame whose step reached its cap on a page whose memory grew past
    // the cap (as memory.size, which never shrinks, does), freed: a new
    // endgame under the same cap is made and solves, what the freed one left
    // within the page the new one's to take; every measure fixed, so the
    // tests running beside it, which share the program's count of bytes held,
    // cannot move it, and the page all memory, so the room their growths
    // reserve in the program's count cannot take the new one's
    #[test]
    fn a_freed_endgame_leaves_the_pages_memory_to_the_next() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        tiny_lexicon("tiny-end-page");
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        let req = endgame_new_request(&format!(
            r#"{{"rack":{rack:?},"board":{},"lexicon":"tiny-end-page","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0,"model":"determinized","exchanges":[0,0],"cuts":false,"max_memory_mb":4}}"#,
            late_board(&racks)
        ));
        // the page's memory, grown past the cap of 4 MiB and kept so
        let handle = holding(0, usize::MAX, || page().endgame_new(&req)).unwrap();
        // the bytes held, as the step's cap reads them: the page's whole
        let step = holding(usize::MAX, 0, || {
            page().endgame_step(handle, &endgame_step_request(r#"{"ms":null}"#))
        });
        assert_eq!(report(&step.unwrap())["stopped"], "memory");
        page().endgame_free(handle).unwrap();
        // the freed endgame's bytes given back: the new one holds none yet
        let again = holding(0, usize::MAX, || page().endgame_new(&req)).unwrap();
        let step = page().endgame_step(again, &endgame_step_request(r#"{"ms":null}"#));
        let answer = report(&step.unwrap());
        assert_eq!(answer["exact"], true, "{answer}");
        page().endgame_free(again).unwrap();
    }

    // two tiles in the bag: the answer is wolges's own search of the position
    // (random_draws; info sets is taken the same way, but its search of even
    // this position is too long for a test), each set of tiles the bag may
    // hold with its deals, and every play valued, the answer's first
    #[test]
    fn an_endgame_with_two_tiles_in_the_bag_is_wolges_s_search() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J];
        let more = r#","model":"info_sets","exchanges":[0,0],"cuts":false"#;
        let handle = endgame_of("tiny-end-bag2", &rack, &others, more).unwrap();
        assert_eq!(endgame_step(handle, r#"{"ms":0}"#)["bag"], 2);
        page().endgame_free(handle).unwrap();
        let (name, model) = ("random_draws", endgame::PegModel::RandomDraws);
        let more = format!(r#","model":"{name}","exchanges":[0,0],"cuts":false"#);
        let handle = endgame_of("tiny-end-bag2", &rack, &others, &more).unwrap();
        let before = endgame_step(handle, r#"{"ms":0}"#);
        assert_eq!(
            before,
            serde_json::json!({"bag": 2, "steps": 0, "nodes": 0, "exact": false,
                    "play": null, "spread": 0.0, "depth": 0,
                    "candidates": [], "endgames": 0,
                    "depth_in_progress": null, "stopped": null}),
            "{name}"
        );
        let answer = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(answer["bag"], 2, "{name}");
        assert_eq!(answer["exact"], true, "{name}");
        assert!(answer["endgames"].as_u64().unwrap() > 0, "{name}: {answer}");
        assert!(answer["nodes"].as_u64().unwrap() > 0, "{name}: {answer}");
        let plain = answer["candidates"].as_array().unwrap();
        assert!(
            plain.iter().all(|c| c.get("draws").is_none()),
            "{name}: {answer}"
        );
        let candidates = &with_draws(handle, &answer);
        let past = endgame_step_request(&format!(r#"{{"ms":0,"draws_of":{}}}"#, candidates.len()));
        assert!(page().endgame_step(handle, &past).is_err(), "{name}");
        let whole = candidates[0]["draws"].as_array().unwrap();
        let part = endgame_step(handle, r#"{"ms":0,"draws_of":0,"draws_range":[1,2]}"#);
        let part = &part["candidates"][0];
        assert_eq!(part["draws"].as_array().unwrap()[..], whole[1..2], "{name}");
        assert_eq!(part["draws_total"], whole.len(), "{name}");
        let past = format!(
            r#"{{"ms":0,"draws_of":0,"draws_range":[{0},{0}]}}"#,
            whole.len() + 1
        );
        let past = endgame_step(handle, &past);
        assert_eq!(
            past["candidates"][0]["draws"],
            serde_json::json!([]),
            "{name}"
        );
        let alone = endgame_step_request(r#"{"ms":0,"draws_range":[0,1]}"#);
        assert!(page().endgame_step(handle, &alone).is_err());
        let brief = endgame_step(handle, r#"{"ms":0,"brief":true}"#);
        let mut state = answer.clone();
        for key in ["candidates", "draws", "tiles", "line"] {
            state.as_object_mut().unwrap().remove(key);
        }
        assert_eq!(brief, state, "{name}");
        assert_eq!(
            endgame_step(handle, r#"{"ms":0,"brief":true,"draws_of":0}"#),
            endgame_step(handle, r#"{"ms":0,"draws_of":0}"#),
            "{name}"
        );
        assert_eq!(answer["play"], candidates[0]["play"], "{name}");
        assert_eq!(answer["value"], candidates[0]["value"], "{name}");
        assert_eq!(answer["win"], candidates[0]["win"], "{name}");
        let all = candidates.len() as u64;
        assert_eq!(answer["moves"], serde_json::json!([all, all]), "{name}");
        assert!(answer.get("draws").is_none(), "{name}: {answer}");
        let draws = candidates[0]["draws"].as_array().unwrap();
        assert!(
            draws
                .iter()
                .all(|d| d["tiles"].as_array().unwrap().len() == 2),
            "{name}: {answer}"
        );
        // every candidate with its own draws, each with its chance to win,
        // the chances making the candidate's win
        for candidate in candidates {
            let own = candidate["draws"].as_array().unwrap();
            assert_eq!(own.len(), draws.len(), "{name}: {candidate}");
            assert_eq!(candidate["exact"], true, "{name}: {candidate}");
            let total = own
                .iter()
                .map(|d| d["count"].as_f64().unwrap())
                .sum::<f64>();
            let won = (own.iter())
                .map(|d| {
                    let win = d["win"].as_f64().unwrap();
                    assert!((0.0..=1.0).contains(&win), "{name}: {candidate}");
                    d["count"].as_f64().unwrap() * win
                })
                .sum::<f64>();
            assert!(
                (won / total - candidate["win"].as_f64().unwrap()).abs() < 1e-9,
                "{name}: {candidate}"
            );
            assert_eq!(
                candidate["deals"].as_f64(),
                Some(total),
                "{name}: {candidate}"
            );
            // under each set, the draws the play makes from it (random_draws),
            // their deals within the set, their gains, and their chances
            // making it; a pass draws nothing
            let passes = candidate["play"]["action"] == "exchange"
                && candidate["play"]["tiles"]
                    .as_array()
                    .is_some_and(Vec::is_empty);
            for row in own {
                if passes {
                    assert!(row.get("drawn").is_none(), "{name}: {row}");
                    continue;
                }
                let drawn = row["drawn"].as_array().unwrap();
                assert!(!drawn.is_empty(), "{name}: {row}");
                let deals = drawn
                    .iter()
                    .map(|d| d["count"].as_f64().unwrap())
                    .sum::<f64>();
                let gain = (drawn.iter())
                    .map(|d| d["count"].as_f64().unwrap() * d["value"].as_f64().unwrap())
                    .sum::<f64>()
                    / deals;
                let chance = (drawn.iter())
                    .map(|d| d["count"].as_f64().unwrap() * d["win"].as_f64().unwrap())
                    .sum::<f64>()
                    / deals;
                assert!(
                    (gain - row["value"].as_f64().unwrap()).abs() < 0.002,
                    "{name}: {row}"
                );
                assert!(
                    (chance - row["win"].as_f64().unwrap()).abs() < 1e-9,
                    "{name}: {row}"
                );
            }
        }

        // wolges's search on the same position
        let Tables {
            kwg, game_config, ..
        } = page()
            .tables("tiny-end-bag2", "noleave", "CrosswordGame")
            .unwrap();
        let mut kibitzer = kibitzer::Kibitzer::new();
        let board = serde_json::from_str::<Vec<Vec<i8>>>(&late_board(
            &rack.iter().chain(&others).copied().collect::<Vec<_>>(),
        ))
        .unwrap();
        kibitzer.prepare(&game_config, &rack, &board).unwrap();
        let vocab = movegen::Vocab::bare(&kwg.kwg);
        let mut solver =
            endgame::EndgameSolver::<kwg::Node24, kwg::Node24, true, Movegen>::with_generator(
                &game_config,
                &vocab,
                kwg.kwg.run_letters(),
                movegen::KurniaMoveGenerator::try_new(&game_config).unwrap(),
            )
            .unwrap();
        let mut sorted = rack.to_vec();
        sorted.sort_unstable();
        let mut progress = endgame::PegBagProgress::new(
            &game_config,
            endgame::PegBagPosition {
                mover: 0,
                board: kibitzer.board_tiles.clone(),
                mover_rack: sorted,
                unseen_tally: kibitzer.available_tally.clone(),
                bag_size: 2,
                score_diff: equity::Equity::ZERO,
                scoreless: [0, 0],
                exchanges: [0, 0],
                model,
                opponent_known: Vec::new(),
            },
            endgame::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: endgame::PegBagRoots::Every,
            },
        )
        .unwrap();
        let result = solver
            .resume_peg(&mut progress, &endgame::Limits::NONE, 1, &[])
            .unwrap()
            .unwrap();
        let play: kibitzer::JsonPlay = result.best_move.as_ref().unwrap().into();
        assert_eq!(
            answer["play"],
            serde_json::to_value(&play).unwrap(),
            "{name}"
        );
        assert_eq!(answer["win"].as_f64().unwrap(), result.win_pct, "{name}");
        assert_eq!(
            answer["value"].as_f64().unwrap(),
            points(result.expected_margin),
            "{name}"
        );
        assert_eq!(draws.len(), progress.splits().0, "{name}");
        page().endgame_free(handle).unwrap();
    }

    // an empty bag's steps, each 64 reads of the clock, deepen on from the
    // depth the steps before finished: never a shallower one, and the steps
    // end with the endgame's own value. Steps that each began at depth 1 again
    // spent their reads walking the depths done and never got past them
    #[test]
    fn an_empty_bags_steps_deepen_on_from_the_depth_finished() {
        let (rack, others) = ([S, E, A, T, C, A, T], [A, T, E, S, E, A, T]);
        let handle = endgame_of("tiny-end-deepen", &rack, &others, "").unwrap();
        make_graph(handle);
        let whole = endgame_of("tiny-end-deepen", &rack, &others, "").unwrap();
        let exact = endgame_step(whole, r#"{"ms":60000}"#);
        assert_eq!(exact["exact"], true);
        let mut finished = 0;
        let mut nodes = 0;
        for step in 1.. {
            assert!(step <= 1000, "the steps did not end in a thousand");
            let answer = report(
                &ticking(|| page().endgame_step(handle, &endgame_step_request(r#"{"ms":64}"#)))
                    .unwrap(),
            );
            // no step searches fewer nodes, whether its answer is taken or
            // not (one may spend its reads growing the table)
            let now = answer["nodes"].as_u64().unwrap();
            assert!(now >= nodes, "step {step}: {now} nodes after {nodes}");
            nodes = now;
            if answer["exact"] == true {
                assert_eq!(answer["value"], exact["value"]);
                assert!(step > 2, "{step} steps");
                break;
            }
            let endgames = page().endgames.lock().unwrap();
            let (depth, _) = endgames.live[&handle].finished.unwrap();
            assert!(
                depth >= finished,
                "step {step}: depth {depth} after {finished}"
            );
            assert_eq!(answer["depth"], depth, "step {step}");
            finished = depth;
        }
        page().endgame_free(handle).unwrap();
        page().endgame_free(whole).unwrap();
    }

    // a tile in the bag, the search stepped: each step's answer counts more
    // endgames and nodes, and says how many moves the pass under way has
    // valued, of all, some step stopping partway through a pass; a last step
    // with no time limit ends the search, every move of its pass valued
    #[test]
    fn a_tile_in_the_bags_steps_count_their_endgames_and_nodes() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I];
        let handle = endgame_of(
            "tiny-end-bag-steps",
            &rack,
            &others,
            r#","model":"random_draws""#,
        )
        .unwrap();
        make_graph(handle);
        let (mut endgames, mut nodes, mut partway) = (0, 0, false);
        let mut counted = |answer: &serde_json::Value| {
            let (now_endgames, now_nodes) = (
                answer["endgames"].as_u64().unwrap(),
                answer["nodes"].as_u64().unwrap(),
            );
            assert!(now_endgames > endgames, "{answer}");
            assert!(now_nodes > nodes, "{answer}");
            (endgames, nodes) = (now_endgames, now_nodes);
            let moves = answer["moves"].as_array().unwrap();
            let (valued, of) = (moves[0].as_u64().unwrap(), moves[1].as_u64().unwrap());
            assert!(valued <= of && of > 0, "{answer}");
            partway |= valued < of;
            (valued, of)
        };
        for _ in 0..50 {
            let answer = report(
                &ticking(|| page().endgame_step(handle, &endgame_step_request(r#"{"ms":4}"#)))
                    .unwrap(),
            );
            assert_eq!(answer["exact"], false, "{answer}");
            counted(&answer);
        }
        let answer = endgame_step(handle, r#"{"ms":60000}"#);
        assert_eq!(answer["exact"], true, "{answer}");
        let (valued, of) = counted(&answer);
        assert_eq!(valued, of);
        assert!(partway, "no step stopped partway through a pass");
        page().endgame_free(handle).unwrap();
    }

    // an empty bag's answer gives way to a step's only when that is exact,
    // deeper, or at its depth worth more, so a step that stopped sooner than
    // one before it leaves the deeper answer
    #[test]
    fn an_empty_bags_answer_gives_way_only_to_a_better_one() {
        let answer = |exact: bool, depth: i8, value: f64| EndgameAnswer {
            stopped: None,
            part: None,
            out_of_memory_in: None,
            bag: 0,
            steps: 1,
            nodes: 0,
            exact,
            play: Some(kibitzer::JsonPlay::Exchange {
                tiles: Vec::new().into(),
            }),
            value: Some(value),
            spread: value,
            depth: Some(depth),
            line: Some(Vec::new()),
            win: None,
            candidates: None,
            endgames: None,
            moves: None,
            depth_in_progress: None,
        };
        let held = answer(false, 3, 5.0);
        assert!(held.gives_way_to(&answer(false, 4, -9.0)), "deeper");
        assert!(held.gives_way_to(&answer(false, 3, 6.0)), "worth more");
        assert!(held.gives_way_to(&answer(true, 2, 1.0)), "exact");
        assert!(!held.gives_way_to(&answer(false, 3, 5.0)), "the same");
        assert!(!held.gives_way_to(&answer(false, 3, 4.0)), "worth less");
        assert!(!held.gives_way_to(&answer(false, 2, 9.0)), "shallower");
        let mut none = answer(false, 0, 0.0);
        none.play = None;
        none.value = None;
        assert!(none.gives_way_to(&answer(false, 1, -3.0)), "no answer yet");
        // an exact answer from a shallower search than the one held keeps the
        // deeper depth; a step that does not give way counts its step
        let mut held = answer(false, 5, 19.0);
        held.take(answer(true, 3, 19.0), false);
        assert!(held.exact, "the exact answer taken");
        assert_eq!(held.depth, Some(5), "the depth fell");
        let mut steps = answer(false, 5, 19.0);
        steps.take(
            EndgameAnswer {
                steps: 7,
                nodes: 99,
                ..answer(false, 4, 30.0)
            },
            false,
        );
        assert_eq!(
            (steps.depth, steps.value, steps.steps, steps.nodes),
            (Some(5), Some(19.0), 7, 99)
        );
        // with a tile in the bag every step's answer is taken, its depth never
        // below the one before
        let mut in_bag = answer(false, 2, 1.0);
        in_bag.take(answer(false, 1, 2.0), true);
        assert_eq!((in_bag.depth, in_bag.value), (Some(2), Some(2.0)));
    }

    // a request that gives no memory caps none, the table growing until the
    // page refuses it more; one that gives MiB caps that many
    #[test]
    fn an_endgame_caps_its_memory_only_when_asked() {
        for (more, cap) in [
            ("", None),
            (r#","max_memory_mb":300"#, Some(300 << 20)),
            (
                r#","max_memory_mb":4096"#,
                Some(4096usize.saturating_mul(1 << 20)),
            ),
            (
                &format!(r#","max_memory_mb":{}"#, usize::MAX)[..],
                Some(usize::MAX),
            ),
        ] {
            let handle = endgame_of("tiny-end-cap", &[S], &[A, T], more).unwrap();
            let max_memory = page().endgames.lock().unwrap().live[&handle].max_memory;
            assert_eq!(max_memory, cap, "{more}");
            page().endgame_free(handle).unwrap();
        }
    }

    // a step says it is out of memory exactly when it stops short of exact
    // holding its cap (1 MiB, less than a buffer kept while it steps holds,
    // whatever other tests hold), in an empty bag's search and in a
    // pre-endgame's; one with no cap never says so
    #[test]
    fn an_endgame_step_says_when_it_is_out_of_memory() {
        let cases = [
            (&[S, E, A, T][..], &[A, T, E][..], ""),
            (
                &[S, B, D, F, G, H, I][..],
                &[E, S, B, D, F, G, H, I, J][..],
                r#","model":"random_draws","exchanges":[0,0]"#,
            ),
        ];
        // a reading of 2 MiB held, past the 1 MiB cap
        let over = 2 << 20;
        for (rack, others, model) in cases {
            for (cap, out) in [("", false), (r#","max_memory_mb":1"#, true)] {
                let more = format!("{model}{cap}");
                let handle = endgame_of("tiny-end-oom", rack, others, &more).unwrap();
                let answer = report(
                    &holding(over, 0, || {
                        page().endgame_step(handle, &endgame_step_request(r#"{"ms":60000}"#))
                    })
                    .unwrap(),
                );
                let short = answer["exact"] == false;
                assert_eq!(
                    answer["stopped"] == "memory",
                    out && short,
                    "{more}: {answer}"
                );
                page().endgame_free(handle).unwrap();
            }
        }
    }

    // an endgame stepped with no time at all makes its graph, takes the table
    // of the one that warms it, and lays its splits a part a step, then
    // answers as one stepped at once; a line asked first makes them too
    #[test]
    fn an_endgame_starts_in_steps() {
        let cases = [
            (&[S, E, A, T][..], &[A, T, E][..], ""),
            (
                &[S, B, D, F, G, H, I][..],
                &[E, S, B, D, F, G, H, I, J][..],
                r#","model":"adversarial","exchanges":[0,0]"#,
            ),
        ];
        for (rack, others, model) in cases {
            let whole = endgame_of("tiny-end-start", rack, others, model).unwrap();
            let expected = endgame_step(whole, r#"{"ms":60000}"#);
            let warmed = format!(r#"{model},"warm_from":{whole}"#);
            let pieces = endgame_of("tiny-end-start", rack, others, model).unwrap();
            let warm = endgame_of("tiny-end-start", rack, others, &warmed).unwrap();
            for handle in [pieces, warm] {
                let starting = || {
                    let endgames = page().endgames.lock().unwrap();
                    !endgames.live[&handle].start.is_empty()
                };
                assert!(starting());
                let mut steps = 0;
                while starting() {
                    let req = endgame_step_request(r#"{"ms":2}"#);
                    let answer = ticking(|| page().endgame_step(handle, &req));
                    let answer = report(&answer.unwrap());
                    assert!(!starting() || answer["exact"] == false, "{answer}");
                    steps += 1;
                    assert!(steps < 100_000);
                }
                assert!(steps > 1, "{steps}");
                let answer = endgame_step(handle, r#"{"ms":60000}"#);
                for field in ["exact", "play", "value", "win"] {
                    assert_eq!(answer[field], expected[field], "{model} {field}");
                }
            }
            for handle in [whole, pieces, warm] {
                page().endgame_free(handle).unwrap();
            }
        }
    }

    // an endgame made under a cap prunes its graph within it: with the
    // program holding all but a byte of the cap the prune has no room, and the
    // endgame takes its lexicon's own graph instead (a pre-endgame, whose own
    // splits have no room either, is out of memory); holding nothing, it takes
    // the pruned one. Either way its answer is the one with no cap
    #[test]
    fn an_endgame_whose_prune_has_no_room_solves_on_its_lexicon() {
        let cases = [
            (&[S, E, A, T][..], &[A, T, E][..], ""),
            (
                &[S, B, D, F, G, H, I][..],
                &[E, S, B, D, F, G, H, I, J][..],
                r#","model":"random_draws","exchanges":[0,0]"#,
            ),
        ];
        let lexicon = "tiny-end-new-room";
        tiny_lexicon(lexicon);
        for (rack, others, model) in cases {
            let racks = rack.iter().chain(others).copied().collect::<Vec<_>>();
            let req = |more: &str| {
                endgame_new_request(&format!(
                    r#"{{"rack":{rack:?},"board":{},"lexicon":"{lexicon}","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{model}{more}}}"#,
                    late_board(&racks)
                ))
            };
            let free = page().endgame_new(&req("")).unwrap();
            let free_answer = endgame_step(free, r#"{"ms":60000}"#);
            page().endgame_free(free).unwrap();
            for (held, on_lexicon) in [((1 << 20) - 1, true), (0, false)] {
                HELD.set(held);
                let capped = page().endgame_new(&req(r#","max_memory_mb":1"#));
                // a pre-endgame's own splits (the position, not the prune)
                // have no room either: out of memory
                if on_lexicon && !model.is_empty() {
                    assert_eq!(capped, Err(OUT_OF_MEMORY.to_string()), "{model}");
                    continue;
                }
                let capped = capped.unwrap();
                make_graph(capped);
                let graph = matches!(
                    *page().endgames.lock().unwrap().live[&capped].kwg,
                    EndgameGraph::Lexicon(..)
                );
                assert_eq!(graph, on_lexicon, "{model} {held}");
                HELD.set(0);
                let capped_answer = report(
                    &page()
                        .endgame_step(capped, &endgame_step_request(r#"{"ms":60000}"#))
                        .unwrap(),
                );
                assert_eq!(capped_answer, free_answer, "{model} {held}");
                page().endgame_free(capped).unwrap();
            }
        }
    }

    // a pre-endgame step whose cap (1 MiB) leaves no room at all takes none:
    // it answers out of memory with no move valued and no root list kept
    // (moves null), and once the room is there it answers as a step with no
    // cap does
    #[test]
    fn a_pre_endgame_step_with_no_room_takes_none() {
        let (rack, others) = ([S, B, D, F, G, H, I], [E, S, B, D, F, G, H, I, J]);
        let model = r#","model":"random_draws","exchanges":[0,0]"#;
        let lexicon = "tiny-end-no-room";
        let free = endgame_of(lexicon, &rack, &others, model).unwrap();
        let free_answer = endgame_step(free, r#"{"ms":60000}"#);
        page().endgame_free(free).unwrap();
        let capped = format!(r#"{model},"max_memory_mb":1"#);
        let handle = endgame_of(lexicon, &rack, &others, &capped).unwrap();
        HELD.set((1 << 20) - 1);
        let step = || {
            report(
                &page()
                    .endgame_step(handle, &endgame_step_request(r#"{"ms":60000}"#))
                    .unwrap(),
            )
        };
        let refused = step();
        assert_eq!(refused["stopped"], "memory", "{refused}");
        assert_eq!(refused["moves"], serde_json::Value::Null, "{refused}");
        assert_eq!(refused["play"], serde_json::Value::Null, "{refused}");
        HELD.set(0);
        let mut roomy = step();
        assert_ne!(roomy["stopped"], "memory", "{roomy}");
        roomy
            .as_object_mut()
            .unwrap()
            .insert("steps".into(), 1.into());
        assert_eq!(roomy, free_answer);
        page().endgame_free(handle).unwrap();
    }

    // draws_of stopped by the cap (1 MiB, less than a buffer kept holds) says
    // so in out_of_memory_in, the answer otherwise the step's own: its play,
    // value, win, moves, and candidates, none with draws. The one test whose
    // cap reads the allocator's own count, moved by a real allocation (other
    // tests' allocations only add to it)
    #[test]
    fn draws_of_stopped_by_the_cap_says_so_and_answers_as_a_step() {
        let handle = endgame_of(
            "tiny-end-oom-draws",
            &[S, B, D, F, G, H, I],
            &[E, S, B, D, F, G, H, I, J],
            r#","model":"random_draws","exchanges":[0,0]"#,
        )
        .unwrap();
        let step = endgame_step(handle, r#"{"ms":60000}"#);
        assert_ne!(step["stopped"], "memory", "{step}");
        let roomy = endgame_step(handle, r#"{"ms":0,"draws_of":0}"#);
        assert!(roomy["candidates"][0]["draws"].is_array(), "{roomy}");
        page()
            .endgames
            .lock()
            .unwrap()
            .live
            .get_mut(&handle)
            .unwrap()
            .max_memory = Some(1 << 20);
        let mut stopped = holding(2 << 20, 0, || {
            endgame_step(handle, r#"{"ms":0,"draws_of":0}"#)
        });
        assert_eq!(stopped["stopped"], "memory", "{stopped}");
        assert_eq!(stopped["out_of_memory_in"], "draws", "{stopped}");
        let fields = stopped.as_object_mut().unwrap();
        fields.insert("stopped".into(), step["stopped"].clone());
        fields.remove("out_of_memory_in");
        assert_eq!(stopped, step);
        for field in ["play", "value", "win", "moves", "candidates"] {
            assert!(step.get(field).is_some(), "{field}: {step}");
        }
        page().endgame_free(handle).unwrap();
    }

    // an endgame warmed by one on a board without a phony played since
    // answers as a cold one does: CAT, a Q under its A, and an O put under its
    // C (OQ no word) leave COD to play down from C, a word no valid move could
    // make on the board before the O
    #[test]
    fn a_warm_endgame_after_a_phony_answers_as_a_cold_one() {
        const D: u8 = 4;
        const O: u8 = 15;
        const Q: u8 = 17;
        let lexicon = "tiny-end-warm-phony";
        let mut words = [&[C, A, T][..], &[C, O, D]]
            .iter()
            .map(|&word| word.into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let graph = Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
            piece.copy_from_slice(&bytes[at..at + piece.len()])
        })
        .unwrap();
        page()
            .kwgs
            .write()
            .unwrap()
            .insert(lexicon.into(), CachedKwg::new(graph).into());
        let board_with = |put: &[(usize, usize, u8)]| {
            let mut board =
                serde_json::from_str::<Vec<Vec<i8>>>(&late_board(&[D, O, E, Q])).unwrap();
            for &(row, col, tile) in put {
                board[row][col] = tile as i8;
            }
            serde_json::to_string(&board).unwrap()
        };
        let endgame_on = |board: &str, others: &[u8], more: &str| {
            let _ = others;
            page().endgame_new(&endgame_new_request(&format!(
                    r#"{{"rack":[{D}],"board":{board},"lexicon":"{lexicon}","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{more}}}"#
                )))
            .unwrap()
        };
        let before = board_with(&[(3, 7, Q)]);
        let after = board_with(&[(3, 7, Q), (3, 6, O)]);
        let source = endgame_on(&before, &[O, E], "");
        endgame_step(source, r#"{"ms":60000}"#);
        let cold = endgame_on(&after, &[E], "");
        let cold_answer = endgame_step(cold, r#"{"ms":60000}"#);
        let warm = endgame_on(&after, &[E], &format!(r#","warm_from":{source}"#));
        let warm_answer = endgame_step(warm, r#"{"ms":60000}"#);
        for field in ["play", "value", "spread"] {
            assert_eq!(
                warm_answer[field], cold_answer[field],
                "{field}: warm {warm_answer} cold {cold_answer}"
            );
        }
        for handle in [source, cold, warm] {
            page().endgame_free(handle).unwrap();
        }
    }

    // a what-if warmed by an endgame before it answers as a cold one does, on
    // fewer nodes, taking that one's table; refused from an endgame of another
    // lexicon, or from no such endgame
    #[test]
    fn a_warm_what_if_answers_as_a_cold_one() {
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let lexicon = "tiny-end-warm";
        let cold = endgame_of(lexicon, &rack, &others, "").unwrap();
        let cold_answer = endgame_step(cold, r#"{"ms":60000}"#);
        assert_eq!(cold_answer["exact"], true);
        let source = endgame_of(lexicon, &rack, &others, "").unwrap();
        assert_eq!(endgame_step(source, r#"{"ms":60000}"#), cold_answer);
        let warm = endgame_of(
            lexicon,
            &rack,
            &others,
            &format!(r#","warm_from":{source}"#),
        )
        .unwrap();
        let warm_answer = endgame_step(warm, r#"{"ms":60000}"#);
        assert_eq!(warm_answer["exact"], true);
        for field in ["play", "value", "spread", "line"] {
            assert_eq!(warm_answer[field], cold_answer[field], "{field}");
        }
        assert!(
            warm_answer["nodes"].as_u64().unwrap() < cold_answer["nodes"].as_u64().unwrap(),
            "{warm_answer} {cold_answer}"
        );
        // the source keeps its answer; its table left it
        assert_eq!(endgame_step(source, r#"{"ms":0}"#), cold_answer);

        // another lexicon
        let other = endgame_of("tiny-end-warm-other", &rack, &others, "").unwrap();
        let err =
            endgame_of(lexicon, &rack, &others, &format!(r#","warm_from":{other}"#)).unwrap_err();
        assert!(err.contains("another lexicon"), "{err}");
        // no such endgame
        page().endgame_free(cold).unwrap();
        let err =
            endgame_of(lexicon, &rack, &others, &format!(r#","warm_from":{cold}"#)).unwrap_err();
        assert!(err.contains("freed"), "{err}");
        for handle in [source, warm, other] {
            page().endgame_free(handle).unwrap();
        }
    }

    // the late board of the racks with these tiles put after its last, each
    // then on the board and unseen no more
    fn late_board_with(racks: &[u8], put: &[u8]) -> String {
        let mut board = serde_json::from_str::<Vec<Vec<i8>>>(&late_board(racks)).unwrap();
        let mut squares = (board[7..].iter_mut().flatten()).skip_while(|tile| **tile != 0);
        for &tile in put {
            *squares.next().unwrap() = tile as i8;
        }
        serde_json::to_string(&board).unwrap()
    }

    // an endgame on this board, player 0 to move, with what more is given
    fn endgame_on(lexicon: &str, rack: &[u8], board: &str, more: &str) -> u32 {
        tiny_lexicon(lexicon);
        page().endgame_new(&endgame_new_request(&format!(
                r#"{{"rack":{rack:?},"board":{board},"lexicon":"{lexicon}","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0{more}}}"#
            )))
        .unwrap()
    }

    // an endgame warmed by another answers as a cold one does, whatever
    // either's bag holds, on a board holding every tile of that one's or not;
    // the source's table moves to it, and the source steps on cold. With tiles
    // in the bag every move is a search of many endgames sharing the one
    // table, this one's from the source
    #[test]
    fn a_warm_endgame_answers_as_a_cold_one_whatever_the_bag() {
        let rack = [S, B, D, F, G, H, I];
        let others = [E, S, B, D, F, G, H, I, J, G];
        let racks = [&rack[..], &others].concat();
        let model = r#","model":"random_draws","exchanges":[0,0]"#;
        let rack_of = |put: &[u8]| {
            let mut left = rack.to_vec();
            for tile in put {
                if let Some(at) = left.iter().position(|held| held == tile) {
                    left.remove(at);
                }
            }
            left
        };
        // each a rack, the tiles put on the board, and with them how many
        // tiles the bag holds
        let positions = [
            (rack.to_vec(), &[][..], 3),
            (rack.to_vec(), &[G][..], 2),
            (rack.to_vec(), &[G, J][..], 1),
            (rack_of(&[S, B]), &[G, J, E, S, B][..], 0),
            (rack_of(&[S, B, D]), &[G, J, E, S, B, H, D][..], 0),
        ];
        let lexicon = "tiny-end-warm-bag";
        let new = |(rack, put, bag): &(Vec<u8>, &[u8], usize), warm: Option<u32>| {
            let mut more = match bag {
                0 => String::new(),
                1 => r#","model":"random_draws""#.into(),
                _ => model.into(),
            };
            if let Some(from) = warm {
                more += &format!(r#","warm_from":{from}"#);
            }
            endgame_on(lexicon, rack, &late_board_with(&racks, put), &more)
        };
        let exact = |handle| {
            let answer = endgame_step(handle, r#"{"ms":60000}"#);
            assert_eq!(answer["exact"], true, "{answer}");
            answer
        };
        // every source with every target, later or earlier
        for source in &positions {
            for target in &positions {
                let cold = new(target, None);
                let cold_answer = exact(cold);
                let from = new(source, None);
                let from_answer = exact(from);
                let warm = new(target, Some(from));
                assert!(page().endgames.lock().unwrap().live[&from].table.is_none());
                let warm_answer = exact(warm);
                let of = format!("bag {} from bag {}", target.2, source.2);
                assert_eq!(warm_answer["bag"], target.2, "{of}");
                for field in ["play", "value", "spread", "win", "exact"] {
                    assert_eq!(warm_answer[field], cold_answer[field], "{of}: {field}");
                }
                // the source steps on cold, to its answer
                let again = endgame_step(from, r#"{"ms":60000}"#);
                for field in ["play", "value", "exact"] {
                    assert_eq!(again[field], from_answer[field], "{of}: {field}");
                }
                for handle in [cold, from, warm] {
                    page().endgame_free(handle).unwrap();
                }
            }
        }
    }

    // a game stepped forward and back: an endgame at a turn, the next turn's
    // warmed by it, and the first again warmed by that, each answering as a
    // cold one does, the first again on fewer nodes, with the bag empty and
    // with tiles in it
    #[test]
    fn a_warm_endgame_steps_forward_then_back() {
        let lexicon = "tiny-end-warm-back";
        let model = r#","model":"random_draws","exchanges":[0,0]"#;
        let rack = [S, E, A, T, C, A, T];
        let early = (
            rack.to_vec(),
            late_board(&[&rack[..], &[A, T, E, E]].concat()),
            "",
        );
        // the mover's AT on row 0, a word no tile of the late board touches
        let mut board = serde_json::from_str::<Vec<Vec<i8>>>(&early.1).unwrap();
        board[0][0..2].copy_from_slice(&[A as i8, T as i8]);
        let late = (
            vec![S, E, C, A, T],
            serde_json::to_string(&board).unwrap(),
            "",
        );
        // with two in the bag, then the mover's CATS, one drawn, and the other
        // side to move with one in the bag
        let bag_rack = [S, B, D, F, G, H, I];
        let bag_others = [E, S, B, D, F, G, H, I, J];
        let bag_board = late_board(&[&bag_rack[..], &bag_others].concat());
        let bag_early = (bag_rack.to_vec(), bag_board, model);
        let mut board = serde_json::from_str::<Vec<Vec<i8>>>(&bag_early.1).unwrap();
        board[2][9] = S as i8;
        let bag_late = (
            bag_others[..7].to_vec(),
            serde_json::to_string(&board).unwrap(),
            r#","model":"random_draws""#,
        );
        for (t0, t1) in [(early, late), (bag_early, bag_late)] {
            let answer = |(rack, board, more): &(Vec<u8>, String, &str), warm: Option<u32>| {
                let warm = warm.map_or(String::new(), |from| format!(r#","warm_from":{from}"#));
                let handle = endgame_on(lexicon, rack, board, &format!("{more}{warm}"));
                let answer = endgame_step(handle, r#"{"ms":60000}"#);
                assert_eq!(answer["exact"], true, "{answer}");
                (handle, answer)
            };
            let (cold0, cold0_answer) = answer(&t0, None);
            let (cold1, cold1_answer) = answer(&t1, None);
            let (first, _) = answer(&t0, None);
            let (next, next_answer) = answer(&t1, Some(first));
            let (back, back_answer) = answer(&t0, Some(next));
            for (warm, cold) in [(&next_answer, &cold1_answer), (&back_answer, &cold0_answer)] {
                for field in ["play", "value", "spread", "win", "exact"] {
                    assert_eq!(warm[field], cold[field], "{field}: {warm} {cold}");
                }
            }
            let (warm, cold) = (&back_answer["nodes"], &cold0_answer["nodes"]);
            assert!(warm.as_u64() < cold.as_u64(), "{warm} {cold}");
            for handle in [cold0, cold1, first, next, back] {
                page().endgame_free(handle).unwrap();
            }
        }
    }

    #[test]
    fn a_warm_endgame_takes_the_table_rather_than_a_copy_alone() {
        alone("page::tests::a_warm_endgame_takes_the_table_rather_than_a_copy");
    }

    // the table a source reserved (8 MiB, far more than an endgame's other
    // state) moves to the endgame it warms: the page holds no second one as
    // that one is made, nor as it steps, with the bag empty or not
    #[test]
    #[ignore = "run alone by a_warm_endgame_takes_the_table_rather_than_a_copy_alone"]
    fn a_warm_endgame_takes_the_table_rather_than_a_copy() {
        let lexicon = "tiny-end-warm-held";
        ROOM.set(usize::MAX - 1);
        let held_bytes = || usize::MAX - 1 - ROOM.get();
        for (rack, others, model) in [
            (
                &[S, B, D, F, G, H, I][..],
                &[E, S, B, D, F, G, H, I, J][..],
                r#","model":"random_draws","exchanges":[0,0]"#,
            ),
            (&[S, E, A, T][..], &[A, T, E][..], ""),
        ] {
            let more = format!(r#"{model},"reserve_mb":8"#);
            let from = endgame_of(lexicon, rack, others, &more).unwrap();
            let before = held_bytes();
            endgame_step(from, r#"{"ms":60000}"#);
            let source = held_bytes();
            assert!(source - before >= 8 << 20, "{model}: {before} {source}");
            let more = format!(r#"{model},"warm_from":{from}"#);
            let warm = endgame_of(lexicon, rack, others, &more).unwrap();
            let made = held_bytes();
            assert!(made < source + (1 << 20), "{model}: {source} {made}");
            let answer = endgame_step(warm, r#"{"ms":60000}"#);
            assert_eq!(answer["exact"], true, "{answer}");
            let stepped = held_bytes();
            assert!(stepped < source + (1 << 20), "{model}: {source} {stepped}");
            for handle in [from, warm] {
                page().endgame_free(handle).unwrap();
            }
        }
    }

    // what endgame_new and endgame_step refuse, each before it solves
    #[test]
    fn an_endgame_refuses_what_it_cannot_solve() {
        let full = [S, E, A, T, C, A, T];
        for (rack, others, more, wanted) in [
            (
                &full[..],
                &[A, T, E, S, E, A, T, E, E][..],
                r#","exchanges":[0,0]"#,
                "model: \"info_sets\", \"determinized\", \"random_draws\", \"adversarial\", or \"cooperative\" with 2 tiles in the bag, found none",
            ),
            (
                &full[..],
                &[A, T, E, S, E, A, T, E, E][..],
                r#","model":"blind","exchanges":[0,0]"#,
                "model: \"info_sets\", \"determinized\", \"random_draws\", \"adversarial\", or \"cooperative\" with 2 tiles in the bag, found \"blind\"",
            ),
            (
                &full[..],
                &[A, T, E, S, E, A, T, E, E][..],
                r#","model":"info_sets""#,
                "exchanges: each player's, with 2 tiles in the bag",
            ),
            (
                &full[..],
                &[A, T, E, S, E, A, T, E, E][..],
                r#","model":"info_sets","exchanges":[0,-1]"#,
                "exchanges: each must be >= 0, found [0, -1]",
            ),
            (
                &[S, E, A, T][..],
                &[A, T, E, S, E, A, T, E][..],
                "",
                "endgame: with a tile in the bag the rack must be full",
            ),
            (
                &[S, E][..],
                &[][..],
                "",
                "endgame: the other side holds no tiles, so the game is over",
            ),
        ] {
            let err = endgame_of("tiny-end-refuse", rack, others, more).unwrap_err();
            assert_eq!(err, wanted);
        }
        let none = endgame_of("tiny-end-refuse", &[S], &[A, T], r#","max_memory_mb":0"#).unwrap();
        let answer = report(
            &page()
                .endgame_step(none, &endgame_step_request(r#"{"ms":60000}"#))
                .unwrap(),
        );
        assert_eq!(answer["stopped"], "memory", "{answer}");
        page().endgame_free(none).unwrap();
        tiny_lexicon("tiny-end-refuse");
        let board = late_board(&[A, T, E]);
        let err = page().endgame_new(&endgame_new_request(&format!(
                r#"{{"rack":[],"board":{board},"lexicon":"tiny-end-refuse","rules":"CrosswordGame","scores":[0,0],"turn":0,"zero_turns":0,"pass_turns":0}}"#
            )))
        .unwrap_err();
        assert_eq!(err, "endgame: the rack is empty");
        let handle = endgame_of("tiny-end-refuse", &[S], &[A, T], "").unwrap();
        let untimed = endgame_step(handle, "{}");
        assert_eq!(untimed["exact"], true);
        assert_eq!(
            page()
                .endgame_step(handle, &endgame_step_request(r#"{"ms":-1}"#))
                .unwrap_err(),
            "ms: -1 is not a time to run"
        );
        page().endgame_free(handle).unwrap();
    }

    // more english tiles, none of them in a tiny lexicon's words
    const B: u8 = 2;
    const D: u8 = 4;
    const F: u8 = 6;
    const G: u8 = 7;
    const H: u8 = 8;
    const I: u8 = 9;
    const J: u8 = 10;

    // a board as json for threats: CAT across row 11 from column 6. Every
    // other tile not unseen and not on the watcher's rack lies in a block from
    // the top left row by row. Its first row and first column hold tiles no
    // word has. So no play touches it.
    fn threats_board(unseen: &[u8], rack: &[u8]) -> String {
        let rules = page().rules.read().unwrap();
        let alphabet = rules["CrosswordGame"].alphabet();
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for &tile in unseen.iter().chain(rack).chain(&[C, A, T]) {
            left[tile as usize] -= 1;
        }
        assert_eq!(left[0], 0, "a blank goes unseen or on the rack");
        let (mut junk, mut others) = (Vec::new(), Vec::new());
        for tile in 1..alphabet.len() {
            for _ in 0..left[tile as usize] {
                if [A, C, E, S, T].contains(&tile) {
                    others.push(tile);
                } else {
                    junk.push(tile);
                }
            }
        }
        let mut board = vec![vec![0i8; 15]; 15];
        let block = junk.len() + others.len();
        assert!(block / 15 < 10, "the block stays clear of CAT");
        for at in 0..block {
            let (row, col) = (at / 15, at % 15);
            board[row][col] = if row == 0 || col == 0 {
                junk.pop()
            } else {
                others.pop().or_else(|| junk.pop())
            }
            .unwrap() as i8;
        }
        board[11][6] = C as i8;
        board[11][7] = A as i8;
        board[11][8] = T as i8;
        serde_json::to_string(&board).unwrap()
    }

    // a threats answer to a request on threats_board, parsed
    fn threats_of(unseen: &[u8], rack: &[u8], more: &str) -> serde_json::Value {
        tiny_lexicon("tiny-threats");
        let req = threats_request(&format!(
            r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame"{more}}}"#,
            serde_json::to_string(rack).unwrap(),
            threats_board(unseen, rack),
        ));
        serde_json::from_str(&page().threats(&req).unwrap()).unwrap()
    }

    fn assert_near(found: &serde_json::Value, want: f64) {
        let found = found.as_f64().unwrap();
        assert!((found - want).abs() < 1e-12, "{found} is not {want}");
    }

    // each square some play places a tile on, as (row, col, square), row by
    // row; every square a tile is on is null, every other one not
    fn threat_squares(answer: &serde_json::Value) -> Vec<(i64, i64, serde_json::Value)> {
        let rows = answer["squares"].as_array().unwrap();
        assert_eq!(rows.len(), 15);
        let mut reached = Vec::new();
        for (row, squares) in (0..).zip(rows) {
            let squares = squares.as_array().unwrap();
            assert_eq!(squares.len(), 15);
            for (col, square) in (0..).zip(squares) {
                if square.is_null() {
                    continue;
                }
                if square["best"] == 0 {
                    assert_eq!(square["chance"], 0.0);
                    assert_eq!(square["expected"], 0.0);
                    assert_eq!(square["reach"], 0.0);
                } else {
                    // a rack holding the best play there holds a play there
                    let (chance, reach) = (square["chance"].as_f64(), square["reach"].as_f64());
                    assert!(reach.unwrap() >= chance.unwrap() - 1e-12, "{square}");
                    reached.push((row, col, square.clone()));
                }
            }
        }
        reached
    }

    // each play, as (down, lane, idx, word, tiles)
    fn threat_plays(answer: &serde_json::Value) -> Vec<serde_json::Value> {
        (answer["plays"].as_array().unwrap().iter())
            .map(|play| {
                serde_json::json!([
                    play["down"],
                    play["lane"],
                    play["idx"],
                    play["word"],
                    play["tiles"]
                ])
            })
            .collect()
    }

    // unseen: two S and seven tiles no word has. A rack of 7 of them is one of
    // C(9, 7) = 36 ways. There are 29 racks: 1 with no S, 7 with one S, and 21
    // with two. Only the one with no S (all seven others) holds no play: each
    // play places one S (cats, scat, as down). So each play, each square some
    // play places a tile on, and the best play are held 35 times in 36.
    #[test]
    fn threats_deal_the_opponent_a_rack_from_the_tiles_unseen() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        let all = threats_of(&unseen, &rack, "");
        assert_eq!(all["racks"], 29);
        assert_eq!(all["count"], 3);
        let mut plays = threat_plays(&all);
        plays.sort_by_key(|play| play.to_string());
        let mut want = vec![
            serde_json::json!([false, 11, 6, [0, 0, 0, S], [S]]),
            serde_json::json!([false, 11, 5, [S, 0, 0, 0], [S]]),
            serde_json::json!([true, 7, 11, [0, S], [S]]),
        ];
        want.sort_by_key(|play| play.to_string());
        assert_eq!(plays, want);
        let listed = all["plays"].as_array().unwrap();
        for play in listed {
            assert_near(&play["chance"], 35.0 / 36.0);
        }
        let top = listed[0]["score"].as_i64().unwrap();
        assert!(
            listed
                .iter()
                .all(|play| play["score"].as_i64().unwrap() <= top)
        );
        assert_near(&all["expected_best"], 35.0 / 36.0 * top as f64);
        assert_eq!(all["bingo"], 0.0);
        assert_eq!(all["exact"], true);
        assert_eq!(all["covered"], 1.0);
        assert_eq!(all["samples"], 0);
        assert!(all["squares"][11][6].is_null());
        let squares = threat_squares(&all);
        assert_eq!(squares.len(), 3);
        for (row, col, square) in &squares {
            assert_near(&square["chance"], 35.0 / 36.0);
            let best = square["best"].as_f64().unwrap();
            assert_near(&square["expected"], 35.0 / 36.0 * best);
            assert_near(&square["reach"], 35.0 / 36.0);
            let (row, col) = (Some(*row), Some(*col));
            let placing = listed.iter().find(|play| {
                let (lane, idx) = (play["lane"].as_i64(), play["idx"].as_i64());
                let word = play["word"].as_array().unwrap();
                let at = word.iter().position(|tile| tile != 0).unwrap() as i64;
                if play["down"] == true {
                    (lane, idx.map(|idx| idx + at)) == (col, row)
                } else {
                    (lane, idx.map(|idx| idx + at)) == (row, col)
                }
            });
            assert_eq!(square["best"], placing.unwrap()["score"]);
        }
        // the best two of them, the best first
        let two = threats_of(&unseen, &rack, r#","count":2"#);
        assert_eq!(two["count"], 3);
        assert_eq!(two["plays"].as_array().unwrap()[..], listed[..2]);
    }

    // the opponent kept an S or a B, alike. With the S it holds every play.
    // With the B its other six are 6 of the 8 left (two S among them): none is
    // an S once in C(8, 6) = 28 ways. So each play is held 1/2 + 1/2 * 27/28 =
    // 55/56 of the time. There are 29 racks: 28 with the S kept, and the one
    // with the B but no S.
    #[test]
    fn threats_weigh_the_leaves_the_opponent_may_have_kept() {
        let kept =
            format!(r#","kept":[{{"tiles":[{S}],"weight":1}},{{"tiles":[{B}],"weight":1}}]"#);
        let answer = threats_of(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I], &kept);
        assert_eq!(answer["racks"], 29);
        for play in answer["plays"].as_array().unwrap() {
            assert_near(&play["chance"], 55.0 / 56.0);
        }
        for (_, _, square) in threat_squares(&answer) {
            assert_near(&square["chance"], 55.0 / 56.0);
        }
        // the same leaves as leaves
        let rack = [0, 0, I, I, I, I, I];
        let mut request = report(&threats_request(&format!(
            r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame"{kept}}}"#,
            serde_json::to_string(&rack).unwrap(),
            threats_board(&[S, S, B, D, F, G, H, I, J], &rack),
        )));
        let held = request.as_object_mut().unwrap().remove("kept").unwrap();
        request["leaves"] = held;
        let again = report(&page().threats(&request.to_string()).unwrap());
        assert_eq!(again, answer);
    }

    // fewer tiles unseen than a rack holds: the opponent holds them all, so
    // every play of them is certain, a blank's as any letter as well as the S
    // as itself (cats with the S, or with the blank as an S)
    #[test]
    fn threats_give_the_opponent_every_tile_unseen_when_too_few_are_left() {
        let answer = threats_of(&[0, S, B], &[0, I, I, I, I, I, I], "");
        assert_eq!(answer["racks"], 1);
        let listed = answer["plays"].as_array().unwrap();
        assert_eq!(answer["count"], listed.len());
        for play in listed {
            assert_eq!(play["chance"], 1.0);
        }
        for (_, _, square) in threat_squares(&answer) {
            assert_eq!(square["chance"], 1.0);
            assert_eq!(square["expected"], square["best"].as_f64().unwrap());
        }
        assert_eq!(
            answer["expected_best"],
            listed[0]["score"].as_f64().unwrap()
        );
        assert!(answer["bingo"].is_null(), "three tiles, not a rack's");
        let plays = threat_plays(&answer);
        let blank_s = -(S as i8);
        for want in [
            serde_json::json!([false, 11, 6, [0, 0, 0, S], [S]]),
            serde_json::json!([false, 11, 6, [0, 0, 0, blank_s], [0]]),
        ] {
            assert!(plays.contains(&want), "{want}");
        }
    }

    // the tiles unseen as counts, the rack then empty: the same answer as the
    // rack gives. Not both.
    #[test]
    fn threats_take_the_tiles_unseen_as_counts() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        let want = threats_of(&unseen, &rack, "");
        let mut counts = vec![0u8; 27];
        for tile in unseen {
            counts[tile as usize] += 1;
        }
        let board = threats_board(&unseen, &rack);
        let req = |rack: &str| {
            threats_request(&format!(
                r#"{{"rack":{rack},"board":{board},"lexicon":"tiny-threats","rules":"CrosswordGame","unseen":{}}}"#,
                serde_json::to_string(&counts).unwrap(),
            ))
        };
        let found = page().threats(&req("[]")).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&found).unwrap(),
            want
        );
        assert_eq!(
            page().threats(&req("[9]")).unwrap_err(),
            "rack, unseen: give one or the other"
        );
    }

    // with ms, one call answers as a step of so long does right after
    // threats_new, the clock moving on 1 each read, and reads no more once ms
    // has passed than the step it is in
    #[test]
    fn threats_with_ms_answer_as_a_step_of_so_long() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        tiny_lexicon("tiny-threats");
        for ms in [0, 3, 34, 60, 1000] {
            let request = |ms: &str| {
                threats_request(&format!(
                    r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame","ms":{ms},"seed":7}}"#,
                    serde_json::to_string(&rack).unwrap(),
                    threats_board(&unseen, &rack),
                ))
            };
            let once = timed(|| page().threats(&request(&ms.to_string()))).unwrap();
            let took = NOW.get()[0];
            assert!(took <= f64::from(ms) + 3.0, "{ms}: {took}");
            let handle = page().threats_new(&request("null")).unwrap();
            let step = threats_step_request(&format!(r#"{{"ms":{ms}}}"#));
            let stepped = timed(|| page().threats_step(handle, &step)).unwrap();
            page().threats_free(handle).unwrap();
            assert_eq!(once, stepped, "{ms}");
            let answer = serde_json::from_str::<serde_json::Value>(&once).unwrap();
            assert_eq!(answer["exact"], ms == 1000, "{ms}");
        }
    }

    // an inference holding no leaves (infer's answer once the bag is empty)
    // deals the opponent the whole rack, as no kept leaves do
    #[test]
    fn threats_given_an_inference_holding_no_leaves_deal_the_whole_rack() {
        let _one = one_infer_test();
        tiny_lexicon("tiny-infer-late");
        let (rack, others) = ([S, E, A, T], [A, T, E]);
        let racks = rack.iter().chain(&others).copied().collect::<Vec<_>>();
        let inference = report(
            &page().infer(&infer_request(&format!(
                r#"{{"rack":{rack:?},"board":{},"lexicon":"tiny-infer-late","leave":"noleave","rules":"CrosswordGame","play":{PASS},"fuzz":{},"list":{}}}"#,
                late_board(&racks),
                infer::FUZZ,
                u32::MAX
            )))
            .unwrap(),
        );
        assert_eq!(inference["count"], 0);
        let handle = inference["handle"].as_u64().unwrap() as u32;
        let (unseen, rack) = ([S, S, B, D, F, G, H, I, J], [0, 0, I, I, I, I, I]);
        let answer = threats_of(&unseen, &rack, &format!(r#","inferred":{handle}"#));
        assert_eq!(answer["racks"], 29);
        assert_eq!(answer, threats_of(&unseen, &rack, ""));
        page().infer_free(handle).unwrap();
    }

    // the opponent known to hold an S: every rack holds one, so every play is
    // certain
    #[test]
    fn threats_deal_around_the_tiles_the_opponent_is_known_to_hold() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        let answer = threats_of(&unseen, &rack, &format!(r#","known":[{S}]"#));
        assert_eq!(answer["racks"], 28);
        for play in answer["plays"].as_array().unwrap() {
            assert_near(&play["chance"], 1.0);
        }
    }

    // threats a step at a time: a step of 32 ms (each read moving the clock 1
    // ms on, read after each rack) counts 16 racks, the likeliest, and draws
    // 16 from the rest, as threats with ms does; a step with no ms
    // counts the rest, the answer then exact and as threats gives it. Freed
    // once only, and no step after.
    #[test]
    fn threats_step_count_every_rack_in_the_end() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        tiny_lexicon("tiny-threats");
        let req = threats_request(&format!(
            r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame","seed":7}}"#,
            serde_json::to_string(&rack).unwrap(),
            threats_board(&unseen, &rack),
        ));
        let handle = page().threats_new(&req).unwrap();
        let step = |ms: &str| {
            let answer = timed(|| {
                page().threats_step(handle, &threats_step_request(&format!(r#"{{{ms}}}"#)))
            })
            .unwrap();
            serde_json::from_str::<serde_json::Value>(&answer).unwrap()
        };
        while step(r#""ms":1"#)["walked"] != 1.0 {}
        let first = step(r#""ms":32"#);
        assert_eq!(first["exact"], false);
        let part = |from, count| timed(|| page().threats_part(handle, from, count));
        assert_eq!(part(0, 1), Err(format!("threats {handle} is not done")));
        assert_near(&first["covered"], 23.0 / 36.0);
        assert_eq!(first["samples"], 16);
        for play in first["plays"].as_array().unwrap() {
            assert_near(&play["chance"], 35.0 / 36.0);
        }
        let mut last = step("");
        assert_eq!(last["exact"], true);
        let few = step(r#""ms":0,"count":2"#);
        assert_eq!(few["plays"].as_array().unwrap().len(), 2);
        for each in [1, 5, u32::MAX] {
            let all = in_parts(each, |from, count| part(from, count).unwrap());
            assert_eq!(report(&all), last["plays"], "{each}");
        }
        assert_eq!(last["covered"], 1.0);
        assert_eq!(last["samples"], 0);
        let mut all = threats_of(&unseen, &rack, "");
        for answer in [&mut last, &mut all] {
            answer.as_object_mut().unwrap().remove("list_ms");
            for play in answer["plays"].as_array_mut().unwrap() {
                let chance = play["chance"].as_f64().unwrap();
                play["chance"] = serde_json::json!((chance * 1e9).round());
            }
        }
        assert_eq!(last, all);
        assert_eq!(page().threats_free(handle), Ok(()));
        let gone = format!("threats {handle}: none such, or freed");
        assert_eq!(page().threats_free(handle), Err(gone.clone()));
        // asked for no count, it keeps as many as its steps list
        let least = page().threats_new(&req).unwrap();
        let two = threats_step_request(r#"{"count":2}"#);
        timed(|| page().threats_step(least, &two)).unwrap();
        for _ in 0..2 {
            let kept = timed(|| page().threats_part(least, 0, 9)).unwrap();
            assert_eq!(report(&kept).as_array().unwrap().len(), 2);
        }
        page().threats_free(least).unwrap();
        assert_eq!(
            timed(|| page().threats_step(handle, &threats_step_request("{}"))),
            Err(gone)
        );
    }

    // a step of no time weighs nothing: before any weighing every chance is 0.
    // Once every rack is weighed, a step of no time lists the plays through a
    // square (S on (11, 9) is cats's alone), as many as asked; a square off
    // the board is refused
    #[test]
    fn threats_step_list_the_plays_through_a_square() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        tiny_lexicon("tiny-threats");
        let req = threats_request(&format!(
            r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame"}}"#,
            serde_json::to_string(&rack).unwrap(),
            threats_board(&unseen, &rack),
        ));
        let handle = page().threats_new(&req).unwrap();
        let step = |more: &str| {
            let answer = page()
                .threats_step(handle, &threats_step_request(&format!("{{{more}}}")))
                .unwrap();
            serde_json::from_str::<serde_json::Value>(&answer).unwrap()
        };
        let none = step(r#""ms":0"#);
        assert_eq!(none["exact"], false);
        assert_eq!(none["covered"], 0.0);
        assert_eq!(none["samples"], 0);
        let all = step("");
        assert_eq!(all["exact"], true);
        let plays = all["plays"].as_array().unwrap();
        assert_eq!(plays.len(), 3);
        let through = step(r#""ms":0,"square":[11,9]"#);
        assert_eq!(through["exact"], true);
        assert_eq!(through["squares"], all["squares"]);
        let listed = through["plays"].as_array().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0]["word"], serde_json::json!([0, 0, 0, S]));
        let two = step(r#""ms":0,"count":2"#);
        assert_eq!(two["plays"].as_array().unwrap()[..], plays[..2]);
        assert!(
            step(r#""ms":0,"square":[0,0]"#)["plays"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            page()
                .threats_step(handle, &threats_step_request(r#"{"ms":0,"square":[15,0]}"#))
                .unwrap_err(),
            "square: [15, 0] is off the board"
        );
        page().threats_free(handle).unwrap();
    }

    // f run with this thread's room set so that its growth past bytes is
    // refused; every other thread allocates as before
    fn refusing_from<T>(bytes: usize, f: impl FnOnce() -> T) -> T {
        let room = ROOM.replace(bytes.min(usize::MAX - 1));
        let answer = f();
        ROOM.set(room);
        answer
    }

    // the ignored test name run alone, in a process of its own, for a test
    // that reads the count of bytes held, which every other test's
    // allocations move
    fn alone(name: &str) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--ignored", "--test-threads", "1"])
            .status()
            .unwrap();
        assert!(status.success(), "{name}");
    }

    fn many_lexicon(name: &str, jumbled: bool) {
        let letters = [A, C, E, S, T];
        let mut words = vec![Vec::new()];
        let mut from = 0;
        for _ in 0..4 {
            let to = words.len();
            for i in from..to {
                for &letter in &letters {
                    let mut word = words[i].clone();
                    word.push(letter);
                    words.push(word);
                }
            }
            from = to;
        }
        let mut words = (words.into_iter())
            .filter(|word| word.len() >= 2)
            .map(|word| word[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = if jumbled {
            build::build(
                build::BuildContent::DawgOnly,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &build::make_alphagrams(&words).unwrap(),
            )
        } else {
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
        }
        .unwrap();
        let graph = Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
            piece.copy_from_slice(&bytes[at..at + piece.len()])
        })
        .unwrap();
        page()
            .kwgs
            .write()
            .unwrap()
            .insert(name.into(), CachedKwg::new(graph).into());
    }

    fn many_threats() -> String {
        many_lexicon("alloc-threats", false);
        let mut unseen = [0u8; 27];
        for tile in [A, C, E, S, T] {
            unseen[tile as usize] = 3;
        }
        threats_request(&format!(
            r#"{{"rack":[],"board":{},"lexicon":"alloc-threats","rules":"CrosswordGame","unseen":{}}}"#,
            cat_board(),
            serde_json::to_string(&unseen).unwrap(),
        ))
    }

    #[test]
    fn a_refused_threats_handle_does_not_use_a_number() {
        let req = many_threats();
        let make = || {
            page()
                .threats_made(serde_json::from_str(&req).unwrap())
                .unwrap()
        };
        let mut made = ThreatsMade::<Kind>::default();
        let threats = make();
        // the bytes the handles' first growth takes
        let growth = refusing_from(usize::MAX - 1, || {
            let mut handles = ThreatsMade::<Kind>::default();
            let room = handles.live.try_reserve(1).map(|()| ROOM.get());
            usize::MAX - 1 - room.unwrap()
        });
        // that growth refused, while the question let go inside the refusal
        // takes what it takes (the first lock of a rules another test made)
        let refused = refusing_from(growth - 1, || made.insert(threats));
        assert_eq!(refused.err().as_deref(), Some(OUT_OF_MEMORY));
        assert!(made.live.is_empty());
        assert_eq!(made.insert(make()).unwrap(), 1);
    }

    #[test]
    fn a_threats_question_refused_its_scratch_answers_out_of_memory() {
        tiny_lexicon("alloc-threats-setup");
        let kwg = page().kwgs.read().unwrap()["alloc-threats-setup"].clone();
        let rules: std::sync::Arc<_> = Rules::new(game_config::make_english_game_config())
            .unwrap()
            .into();
        let mut unseen = [0u8; 27];
        unseen[A as usize] = 1;
        let req = threats_request(&format!(
            r#"{{"board":{},"lexicon":"alloc-threats-setup","rules":"CrosswordGame","unseen":{},"seed":1}}"#,
            cat_board(),
            serde_json::to_string(&unseen).unwrap(),
        ));
        let mut room = threats::ThreatsRoom::new(Some(rules.own_generator().unwrap()));
        let mut kibitzer = kibitzer::Kibitzer {
            available_tally: Vec::with_capacity(unseen.len()),
            board_tiles: Vec::with_capacity(15 * 15),
        };
        let mut make =
            |req| page().threats_in_room(req, kwg.clone(), rules.clone(), &mut kibitzer, &mut room);
        let small = serde_json::from_str(&req).unwrap();
        // enough to deal one tile, but not for the per-square score scratch
        let refused = refusing_from(768, || make(small));
        assert_eq!(refused.err().as_deref(), Some(OUT_OF_MEMORY));
        let mut retried = make(serde_json::from_str(&req).unwrap()).unwrap();
        let answer = retried.once((None, None), &|| 0.0).unwrap();
        let answer = serde_json::from_str::<serde_json::Value>(&answer).unwrap();
        assert_eq!(answer["racks"], 1);
    }

    // run alone though only its own thread is refused: its walk generates on a
    // generator its rules lend, made or grown by whichever test last held it,
    // and given back into their shared list, so what it allocates inside the
    // refusal depends on the tests beside it
    #[test]
    fn a_threats_walk_refused_its_growth_answers_out_of_memory_alone() {
        alone("page::tests::a_threats_walk_refused_its_growth_answers_out_of_memory");
    }

    #[test]
    #[ignore = "run alone by a_threats_walk_refused_its_growth_answers_out_of_memory_alone"]
    fn a_threats_walk_refused_its_growth_answers_out_of_memory() {
        let req = many_threats();
        let step = |handle: u32, more: &str| {
            let answer = page()
                .threats_step(handle, &threats_step_request(&format!("{{{more}}}")))
                .unwrap();
            serde_json::from_str::<serde_json::Value>(&answer).unwrap()
        };
        // a refused step's answer is read once the count is back
        let raw = |handle: u32, request: &str| page().threats_step(handle, request).unwrap();
        let (one, all) = (
            threats_step_request(r#"{"count":1}"#),
            threats_step_request("{}"),
        );
        let read = |answer: String| serde_json::from_str::<serde_json::Value>(&answer).unwrap();
        let whole = page().threats_new(&req).unwrap();
        let walked = step(whole, r#""count":1"#);
        assert_eq!(walked["exact"], true);
        assert!(walked.get("out_of_memory").is_none());
        assert!(walked["count"].as_u64().unwrap() > 1);
        // refused from 1 GiB, then from half as much again till the walk is
        let mut from = 1 << 30;
        let (short, refused) = loop {
            let short = page().threats_new(&req).unwrap();
            let refused = read(refusing_from(from, || raw(short, &one)));
            if refused["out_of_memory"] == true {
                break (short, refused);
            }
            page().threats_free(short).unwrap();
            from /= 2;
            assert!(from > 0, "{refused}");
        };
        assert_eq!(refused["exact"], false);
        let again = step(short, "");
        assert_eq!(again["out_of_memory"], true);
        assert_eq!(again["walked"], refused["walked"]);
        page().threats_free(short).unwrap();
        let listed = step(whole, "");
        let count = listed["count"].as_u64().unwrap();
        assert_eq!(listed["plays"].as_array().unwrap().len() as u64, count);
        let bytes = listed.to_string().len() / 2;
        let refused = read(refusing_from(bytes, || raw(whole, &all)));
        assert_eq!(refused["out_of_memory"], true);
        assert!(refused["plays"].as_array().unwrap().is_empty());
        assert_eq!(refused["squares"], listed["squares"]);
        assert_eq!(step(whole, ""), listed);
        page().threats_free(whole).unwrap();
    }

    #[test]
    fn a_threats_count_is_more_than_32_bits() {
        let rules = Rules::new(game_config::make_english_game_config()).unwrap();
        let found = ThreatsAnswer {
            racks: 0,
            count: u64::from(u32::MAX) + 1,
            expected_best: 0.0,
            bingo: None,
            covered: 0.0,
            samples: 0,
            list_ms: 0.0,
            exact: false,
            walked: 0.0,
            plays: [(); 0],
            squares: [(); 0],
            out_of_memory: false,
        };
        let answer = serde_json::from_str::<serde_json::Value>(
            &try_json_kept(&rules, &found).unwrap().unwrap(),
        )
        .unwrap();
        assert_eq!(answer["count"], u64::from(u32::MAX) + 1);
    }

    #[test]
    fn a_sim_refused_its_iterations_growth_answers_out_of_memory() {
        let sim = cat_sim("tiny-sim-oom");
        let step = |iterations: usize| {
            let answer = page().sim_step(
                sim,
                &sim_step_request(&format!(r#"{{"iterations":{iterations},"prune":false}}"#)),
            );
            serde_json::from_str::<serde_json::Value>(&answer.unwrap()).unwrap()
        };
        // each candidate's lists full, as they grow to twice their room
        while step(1)["iterations"] != 1 << 11 {}
        let capacity = 1 << 11;
        let before = step(0);
        let one = sim_step_request(r#"{"iterations":1,"prune":false}"#);
        // read once the count is back
        let refused = refusing_from((capacity + 1) * std::mem::size_of::<f64>(), || {
            page().sim_step(sim, &one)
        });
        let refused = serde_json::from_str::<serde_json::Value>(&refused.unwrap()).unwrap();
        assert_eq!(refused["out_of_memory"], true);
        assert_eq!(refused["stepped"], 0);
        assert_eq!(refused["iterations"], before["iterations"]);
        let after = step(1);
        assert_eq!(after["out_of_memory"], true);
        assert_eq!(after["stepped"], 0);
        assert!(before.get("out_of_memory").is_none());
        page().sim_free(sim).unwrap();
    }

    #[test]
    fn an_analyze_refused_its_growth_answers_out_of_memory() {
        for (lexicon, rules, jumbled) in [
            ("alloc-analyze", "CrosswordGame", false),
            ("alloc-analyze-jumbled", "WordSmog", true),
        ] {
            many_lexicon(lexicon, jumbled);
            let req = format!(
                r#"{{"rack":[{A},{C},{E},{S},{T},0,0],"board":{},"count":{},"lexicon":"{lexicon}","leave":"noleave","rules":"{rules}","exchanges":0,"pass_as_candidate":false}}"#,
                cat_board(),
                usize::MAX,
            );
            let ask = || page().analyze(&req);
            let plays = serde_json::from_str::<serde_json::Value>(&ask().unwrap()).unwrap();
            assert!(plays.as_array().unwrap().len() > 1, "{rules}");
            let mut from = 1 << 30;
            let refused = loop {
                match refusing_from(from, ask) {
                    Ok(_) => from /= 2,
                    refused => break refused,
                }
                assert!(from > 0, "{rules}");
            };
            assert_eq!(refused, Err(OUT_OF_MEMORY.to_string()), "{rules}");
        }
    }

    // an inference's leaves and an endgame's candidates, all and in a range,
    // refused the room their text takes; asked again, each is as before
    #[test]
    fn a_long_answer_refused_its_growth_is_out_of_memory() {
        let _one = one_infer_test();
        tiny_lexicon("alloc-infer");
        let told = page().infer(&infer_request(&format!(
            r#"{{"rack":[],"board":{},"lexicon":"alloc-infer","leave":"noleave","rules":"CrosswordGame","play":{LATE_CATS},"fuzz":{},"list":{}}}"#,
            infer_board(),
            infer::FUZZ,
            u32::MAX,
        )));
        let inference = report(&told.unwrap())["handle"].as_u64().unwrap() as u32;
        let endgame = endgame_of(
            "alloc-end",
            &[S, B, D, F, G, H, I],
            &[E, S, B, D, F, G, H, I],
            r#","model":"random_draws""#,
        )
        .unwrap();
        endgame_step(endgame, r#"{"ms":60000}"#);
        let [every, some] = ["null", "[0,1000]"].map(|range| {
            endgame_step_request(&format!(r#"{{"ms":0,"candidates_range":{range}}}"#))
        });
        let asks: [&dyn Fn() -> Result<String, String>; 3] = [
            &|| page().infer_part(inference, 0, u32::MAX),
            &|| page().endgame_step(endgame, &every),
            &|| page().endgame_step(endgame, &some),
        ];
        for (i, ask) in asks.into_iter().enumerate() {
            let whole = ask().unwrap();
            assert!(whole.len() > 500, "{i}: {whole}");
            let refused = refusing_from(whole.len() / 2, ask);
            assert_eq!(refused, Err(OUT_OF_MEMORY.to_string()), "{i}");
            assert_eq!(ask().unwrap(), whole, "{i}");
        }
        page().infer_free(inference).unwrap();
        page().endgame_free(endgame).unwrap();
    }

    #[test]
    fn an_endgame_reserving_more_than_the_page_holds_still_answers() {
        for mb in [usize::MAX, isize::MAX as usize >> 20] {
            let handle = endgame_of(
                "tiny-end-reserve",
                &[S, E, A, T],
                &[A, T, E],
                &format!(r#","reserve_mb":{mb}"#),
            )
            .unwrap();
            let answer = endgame_step(handle, r#"{"ms":60000}"#);
            assert_eq!(answer["exact"], true, "{mb}");
            page().endgame_free(handle).unwrap();
        }
    }

    // a json value's keys, sorted
    fn keys_of(value: &serde_json::Value) -> Vec<String> {
        let mut keys = value
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys
    }

    // the stable exports' answers keep their keys, on one fixed position
    #[test]
    fn the_stable_exports_keep_their_json_keys() {
        let lexicon = "tiny-stable-keys";
        tiny_lexicon(lexicon);
        let position = format!(
            r#""rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"noleave","rules":"CrosswordGame""#,
            cat_board()
        );
        let analyzed = report(
            &page()
                .analyze(&format!(
                    r#"{{{position},"count":3,"exchanges":0,"pass_as_candidate":false}}"#
                ))
                .unwrap(),
        );
        let analyzed_plays = analyzed.as_array().unwrap();
        assert!(!analyzed_plays.is_empty());
        for one in analyzed_plays {
            assert_eq!(
                keys_of(one),
                ["action", "down", "equity", "idx", "lane", "score", "word"]
            );
        }
        let scored = report(
            &page()
                .play_score(&format!(
                    r#"{{{position},"plays":[{},{PASS}]}}"#,
                    analyzed[0]
                ))
                .unwrap(),
        );
        assert_eq!(
            keys_of(&scored[0]),
            [
                "action",
                "canonical",
                "down",
                "equity",
                "idx",
                "invalid_words",
                "lane",
                "result",
                "score",
                "valid",
                "word"
            ]
        );
        assert_eq!(
            keys_of(&scored[1]),
            [
                "action",
                "canonical",
                "equity",
                "invalid_words",
                "result",
                "tiles",
                "valid"
            ]
        );
        let hooked = report(
            &page()
                .hooks(&format!(
                    r#"{{"board":{},"lexicon":"{lexicon}","rules":"CrosswordGame"}}"#,
                    cat_board()
                ))
                .unwrap(),
        );
        assert_eq!(keys_of(&hooked), ["squares"]);
        assert_eq!(
            keys_of(&hooked["squares"][0]),
            ["across", "col", "down", "row"]
        );
        let sim = cat_sim("tiny-stable-keys-sim");
        let stepped = step(sim, r#"{"iterations":4,"prune":false}"#);
        assert_eq!(
            keys_of(&stepped),
            [
                "candidates",
                "iterations",
                "noise_z",
                "progress",
                "stepped",
                "stopped"
            ]
        );
        let candidate = &stepped["candidates"][0];
        assert_eq!(
            keys_of(candidate),
            [
                "change",
                "deals",
                "equity",
                "exact",
                "leaves",
                "lost",
                "n",
                "objective",
                "play",
                "plies",
                "spread",
                "state",
                "tied",
                "win"
            ]
        );
        assert_eq!(keys_of(&candidate["equity"]), ["mean", "variance"]);
        assert_eq!(
            keys_of(&candidate["plies"][0]),
            ["bingo", "lead", "n", "player", "score"]
        );
        page().sim_free(sim).unwrap();
        let endgame = endgame_of("tiny-stable-keys-end", &[S, E, A, T], &[A, T, E], "").unwrap();
        let solved = endgame_step(endgame, r#"{"ms":60000}"#);
        assert_eq!(
            keys_of(&solved),
            [
                "bag", "depth", "exact", "line", "nodes", "play", "spread", "steps", "stopped",
                "value"
            ]
        );
        assert_eq!(keys_of(&solved["line"][0]), ["play", "value"]);
        page().endgame_free(endgame).unwrap();
    }

    // a request of every field, none missing as read, and each left out in
    // turn refused, the refusal giving its name
    fn refuses_each_left_out(all: serde_json::Value, read: impl Fn(&str) -> Result<(), String>) {
        if let Err(err) = read(&all.to_string()) {
            assert!(!err.contains("missing field"), "{err}");
        }
        for field in keys_of(&all) {
            let mut fewer = all.clone();
            fewer.as_object_mut().unwrap().remove(&field);
            let err = read(&fewer.to_string()).unwrap_err();
            assert!(
                err.contains(&format!("missing field `{field}`")),
                "{field}: {err}"
            );
        }
    }

    fn read_as<T: serde::de::DeserializeOwned>(text: &str) -> Result<(), String> {
        serde_json::from_str::<T>(text)
            .map(drop)
            .map_err(|err| err.to_string())
    }

    #[test]
    fn sim_step_requests_refuse_each_field_left_out() {
        refuses_each_left_out(
            report(&sim_step_request(r#"{"prune":false}"#)),
            read_as::<SimStepRequest>,
        );
    }

    #[test]
    fn threats_requests_refuse_each_field_left_out() {
        refuses_each_left_out(
            report(&threats_request(
                r#"{"board":[],"lexicon":"x","rules":"z"}"#,
            )),
            read_as::<ThreatsRequest>,
        );
    }

    #[test]
    fn threats_step_requests_refuse_each_field_left_out() {
        refuses_each_left_out(
            report(&threats_step_request("{}")),
            read_as::<ThreatsStepRequest>,
        );
    }

    fn cache_klv(key: String, table: CachedKlv) -> Result<(), String> {
        page().forget_infer_tables(&key)?;
        page()
            .klvs
            .write()
            .map_err(err_to_str)?
            .insert(key, table.into());
        Ok(())
    }
}
