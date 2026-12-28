// Copyright (C) 2020-2026 Andy Kurnia.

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
// layout as it comes (kwg::Kwg::from_reader), so a load holds one copy of it,
// not two; a leave table likewise
// (klv::Klv::from_reader).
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
// prepare (one prepared board an instance), the rack each rack generated is
// written in, and its count of the racks; buffers kept, only grown
type DrawValueRoom = (simmer::DrawValueRoom, Vec<u8>, Vec<usize>);

// what a page asks of a kind of game past what the shell does
pub trait PageKind: GameKind {
    // the best plays by equity, one of those that differ in nothing a page
    // shows; false where memory was refused. seen: buffers kept for it
    fn list<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        seen: (&mut interned::Interned, &mut Vec<u8>),
    ) -> error::Returns<bool>;

    // what pruning a word graph leaves behind it, let go
    fn let_go_of_prune(_: &mut Self::Moves) {}
}

impl<G: movegen::LaneBits + 'static, const JUMPS: bool, const ANY_SIDE: bool> PageKind
    for Words<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>>
{
    fn list<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        params: &movegen::GenMovesParams<'_, N, L>,
        (seen, key): (&mut interned::Interned, &mut Vec<u8>),
    ) -> error::Returns<bool> {
        let mut refused = false;
        seen.clear();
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
        moves.gen_moves_filtered_lean_walked::<movegen::OncePerScore, _, _>(
            params,
            movegen::PlacePredicate::AcceptAll,
            klv::AdjustLeave::Identity,
            match params.board_snapshot.game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                    movegen::EquityPredicate::AcceptAll
                }
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                    movegen::EquityPredicate::Dyn(&mut dedup)
                }
            },
        )?;
        Ok(!refused)
    }

    fn let_go_of_prune(moves: &mut Self::Moves) {
        moves.let_go_of_prune();
    }
}

pub struct Page<K: PageKind> {
    host: Host,
    kwgs: Cache<CachedKwg>,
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
    inferences: std::sync::Mutex<Inferences>,
    threats: std::sync::Mutex<ThreatsMade<K>>,
    sims: std::sync::Mutex<Sims<K>>,
    shortlists: std::sync::Mutex<Shortlists<K>>,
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
        Ok(Self {
            host,
            kwgs: Default::default(),
            klvs: std::sync::RwLock::new(klvs),
            rules: std::sync::Arc::new(std::sync::RwLock::new(cached)),
            late_kwgs: Default::default(),
            infer_tables: Default::default(),
            draw_values: std::sync::Mutex::new((
                simmer::DrawValueRoom::empty(),
                Vec::new(),
                Vec::new(),
            )),
            inferences: Default::default(),
            threats: Default::default(),
            sims: Default::default(),
            shortlists: Default::default(),
        })
    }

    fn kwg(&self, key: &str) -> Result<std::sync::Arc<CachedKwg>, String> {
        cached(&self.kwgs, key, "missing kwg")
    }

    fn klv(&self, key: &str) -> Result<std::sync::Arc<CachedKlv>, String> {
        cached(&self.klvs, key, "missing klv")
    }

    fn rules(&self, key: &str) -> Result<std::sync::Arc<CachedRules<K>>, String> {
        cached(&self.rules, key, "missing game_config")
    }

    // a word graph in the layout of a kwg (Node22) or a kbwg (Node24), its
    // bytes read a piece at a time
    pub fn load_kwg<N: kwg::Node>(
        &self,
        key: String,
        len: usize,
        read: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), String> {
        let graph = Kwg::from_reader::<N>(len, read).map_err(wolges_err)?;
        self.forget_late_kwg(&key)?;
        let mut kwgs = self.kwgs.write().map_err(err_to_str)?;
        kwgs.insert(key, CachedKwg::new(graph).into());
        Ok(())
    }

    // a leave table, its graph in either layout, in place of any before it,
    // and the inference tables made from that one forgotten
    pub fn load_klv<N: kwg::Node>(
        &self,
        key: String,
        len: usize,
        read: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), String> {
        let table = Klv::from_reader::<N>(len, read).map_err(wolges_err)?;
        let table = CachedKlv::new(table)?;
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
        let (min_leave, max_leave) = table.leave_range();
        let (min_leave, max_leave) = (min_leave.raw(), max_leave.raw());
        if min_leave < -LEAVE_LIMIT || max_leave > LEAVE_LIMIT {
            return_error!(format!(
                "leave: has values from {min_leave} to {max_leave} thousandths of a point, past {LEAVE_LIMIT} either way"
            ));
        }
        Ok(Self {
            max_tile: table.max_tile(),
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
        let free = self.movegens.lock().map_err(err_to_str)?.pop();
        let movegen = match free {
            Some(mut movegen) => {
                movegen.reset_for_another_kwg();
                movegen
            }
            None => K::Moves::new_in(&self.game_config),
        };
        Ok(Lent {
            rules: self,
            movegen: Some(movegen),
        })
    }

    // a generator of its own for what outlives a request (a threats question,
    // a sim, an endgame), the free one if any (so that no second is made while
    // it sits idle), let go with what takes it: one such grows its generator's
    // buffers as far as it walks, and the rules keep none so grown
    fn own_generator(&self) -> Result<K::Moves, String> {
        let free = self.movegens.lock().map_err(err_to_str)?.pop();
        match free {
            Some(mut movegen) => {
                movegen.reset_for_another_kwg();
                Ok(movegen)
            }
            None => Ok(K::Moves::new_in(&self.game_config)),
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

        let mut taken = Taken::<AnalyzeRoom>::from(&game_config.analyze_rooms)?;
        let room = &mut *taken;
        let kibitzer = &mut room.kibitzer;
        kibitzer
            .prepare(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;

        let mut move_generator = game_config.lend()?;
        let vocab_view = movegen::Vocab::bare(&kwg.kwg);
        let board_snapshot = &movegen::BoardSnapshot::new(
            &kibitzer.board_tiles,
            &game_config,
            &vocab_view,
            &klv.klv,
        );

        let listed = K::list(
            &mut move_generator,
            &movegen::GenMovesParams {
                board_snapshot,
                rack: &req.rack,
                max_gen: req.max_gen,
                num_exchanges_by_this_player: req.exchanges,
                pass_policy: if req.pass_as_candidate {
                    movegen::PassPolicy::AsACandidate
                } else {
                    movegen::PassPolicy::OnlyWhenForced
                },
                dynamic_leaves: None,
            },
            (&mut room.seen, &mut room.key),
        )
        .map_err(wolges_err)?;
        if !listed || move_generator.out_of_memory() {
            return_error!(OUT_OF_MEMORY.to_string());
        }

        match try_json_kept(&game_config, &ValuedPlaysJson(move_generator.plays()))? {
            Some(json) => Ok(json),
            None => Err(OUT_OF_MEMORY.into()),
        }
    }
}

// valued plays as a list of kibitzer::JsonPlayWithEquity writes them, each
// written from where it is held
struct ValuedPlaysJson<'a>(&'a [movegen::ValuedMove]);

impl serde::Serialize for ValuedPlaysJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(kibitzer::JsonPlayRefWithEquity::from))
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
            .prepare(&game_config, &req.rack, &req.board_tiles)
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
#[serde(tag = "result")]
enum ScoredPlayRef<'a> {
    #[serde(rename = "error")]
    Error { error: String },
    #[serde(rename = "scored")]
    Scored {
        canonical: bool,
        valid: bool,
        invalid_words: WordsJson<'a>,
        #[serde(flatten)]
        json_play_with_equity: kibitzer::JsonPlayRefWithEquity<'a>,
    },
}

// words held as one list of tiles and each word's end, written as a list of
// lists
struct WordsJson<'a> {
    words: &'a [u8],
    ends: &'a [usize],
}

impl serde::Serialize for WordsJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        serializer.collect_seq(
            starts
                .zip(self.ends)
                .map(|(from, &to)| &self.words[from..to]),
        )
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
            let adjusted = decode_json_play(json_play).and_then(|play| {
                ps.validate_play(board_snapshot, game_state, &play)
                    .map(|adjusted| (play, adjusted))
                    .map_err(|err| err.to_string())
            });
            let (play, adjusted_play) = match adjusted {
                Err(err) => {
                    seq.serialize_element(&ScoredPlayRef::Error { error: err })?;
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
            seq.serialize_element(&ScoredPlayRef::Scored {
                canonical: is_canonical,
                valid: word_ends.is_empty(),
                invalid_words: WordsJson {
                    words,
                    ends: word_ends,
                },
                json_play_with_equity: kibitzer::JsonPlayRefWithEquity {
                    equity: recounted_equity as f64 / equity::SCALE as f64,
                    play: (&canonical_play).into(),
                },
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
    lexicon: String,
    leave: String,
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

impl<K: PageKind> Page<K> {
    pub fn draw_value_prepare(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<DrawValuePrepareRequest>(req_str).map_err(err_to_str)?;
        let Tables {
            kwg,
            klv,
            game_config,
        } = self.tables(&req.lexicon, &req.leave, &req.rules)?;
        // the board read alone: kept and unseen are taken as given
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        let len = usize::from(game_config.alphabet().len());
        let kept = tally_of(len, "kept", &req.kept)?;
        let unseen = tally_of(len, "unseen", &req.unseen)?;
        let (kept, unseen) = (&kept[..len], &unseen[..len]);
        let vocab = movegen::Vocab::bare(&kwg.kwg);
        let board_snapshot =
            &movegen::BoardSnapshot::new(&kibitzer.board_tiles, &game_config, &vocab, &klv.klv);
        let mut move_generator = game_config.lend()?;
        // each rack generated while the draws are few, else the census sheet
        // in the inference tables of these rules and this leave table, kept
        // for the next call as infer keeps them (rules no sheet is made for
        // generate each rack)
        let mut room = self.draw_values.lock().map_err(err_to_str)?;
        let (value_room, rack, ways) = &mut *room;
        let k = infer::draw_size(&game_config, kept, unseen).map_err(wolges_err)?;
        let generate = (game_config.supports(game_config::Op::Inference).is_err())
            || infer::draw_value_generates(&game_config, &vocab, (kept, unseen, k), ways);
        if generate {
            infer::draw_value_generated(
                (value_room, rack),
                &mut *move_generator,
                board_snapshot,
                (kept, unseen),
            )
        } else {
            let mut cached = self.infer_tables.lock().map_err(err_to_str)?;
            let tables =
                held_infer_tables(&mut cached, (&req.rules, &req.leave), &game_config, &klv)?;
            infer::draw_value_best(
                tables,
                value_room,
                &mut *move_generator,
                board_snapshot,
                (kept, unseen),
            )
        }
        .map_err(wolges_err)?;
        let (mean, sd, ways) = value_room.prepared().ok_or("no draws prepared")?;
        serde_json::to_string(&DrawValuePrepared {
            mean,
            sd,
            draws: ways.into(),
        })
        .map_err(err_to_str)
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
            .prepare(&game_config, &[], &req.board_tiles)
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

// the inference tables of these rules and this leave table: the set held if it
// is theirs, else made in its place
fn held_infer_tables<'a>(
    cached: &'a mut Option<HeldInfer>,
    (rules, leave): (&str, &str),
    game_config: &game_config::GameConfig,
    klv: &CachedKlv,
) -> Result<&'a mut infer::InferTables, String> {
    if !(cached.as_ref()).is_some_and(|held| held.rules == rules && held.leave == leave) {
        // the set held goes before the next is made, never two at once
        *cached = None;
        let tables = infer::InferTables::new(game_config, &klv.klv).map_err(wolges_err)?;
        *cached = Some(HeldInfer {
            rules: rules.to_owned(),
            leave: leave.to_owned(),
            tables,
        });
    }
    Ok(&mut cached.as_mut().ok_or("no inference tables")?.tables)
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
            .prepare(&game_config, &[], &req.board_tiles)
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
    // the lexicon's graph pruned for the board: the one held when it was
    // pruned for these rules and this very board, else pruned anew from the
    // lexicon's own and held in its place (as wolges's sims keep theirs). A
    // board with tiles added is pruned anew too: the tiles may be a phony left
    // standing, beside which a valid move makes a word the graph held dropped
    fn late_kwg(
        &self,
        lexicon: &str,
        rules: &str,
        game_config: &CachedRules<K>,
        board_tiles: &[u8],
        kwg: &CachedKwg,
    ) -> Result<std::sync::Arc<CachedKwg>, String> {
        let mut cached = self.late_kwgs.write().map_err(err_to_str)?;
        if let Some(held) = cached.get(lexicon)
            && held.rules == rules
            && held.board_tiles[..] == board_tiles[..]
        {
            return Ok(held.kwg.clone());
        }
        // the graph held is pruned again in place when nothing else holds it
        if let Some(held) = cached.get_mut(lexicon).and_then(std::sync::Arc::get_mut)
            && let Some(pruned) = std::sync::Arc::get_mut(&mut held.kwg)
            && let Some(nodes) = std::sync::Arc::get_mut(&mut pruned.kwg)
        {
            if let Err(e) = prune_into(game_config, board_tiles, kwg, nodes) {
                cached.remove(lexicon);
                return Err(e);
            }
            pruned.max_tile = pruned.kwg.0.iter().map(kwg::Node::tile).max();
            held.rules.clear();
            held.rules.push_str(rules);
            if held.board_tiles.len() == board_tiles.len() {
                held.board_tiles.copy_from_slice(board_tiles);
            } else {
                held.board_tiles = board_tiles.into();
            }
            return Ok(held.kwg.clone());
        }
        // else the graph held goes before the next is made, never two at once
        cached.remove(lexicon);
        let pruned =
            std::sync::Arc::new(CachedKwg::new(pruned_kwg(game_config, board_tiles, kwg)?));
        cached.insert(
            lexicon.into(),
            HeldLateKwg {
                rules: rules.into(),
                board_tiles: board_tiles.into(),
                kwg: pruned.clone(),
            }
            .into(),
        );
        Ok(pruned)
    }
}

// the lexicon's words the board can still take, whatever the racks, made into
// a graph of their own, as wolges's endgame command prunes its own: the same
// answers, a far smaller graph to generate on. It is made in the nodes the
// lexicon's pruner was last given, if any
fn pruned_kwg<K: PageKind>(
    game_config: &CachedRules<K>,
    board_tiles: &[u8],
    lexicon: &CachedKwg,
) -> Result<Kwg, String> {
    let mut graph = kwg::Kwg(Vec::new());
    prune_into(game_config, board_tiles, lexicon, &mut graph)?;
    Ok(graph)
}

// pruned_kwg_within's graph, with no run letters
fn pruned_graph_within<K: PageKind>(
    game_config: &CachedRules<K>,
    board_tiles: &[u8],
    lexicon: &CachedKwg,
    memory: &endgame::MemoryLimit,
) -> Result<Option<Kwg>, String> {
    let empty_klv = Klv::empty().map_err(wolges_err)?;
    let mut words = Vec::<bites::Bites>::new();
    let mut refused = false;
    let pruned = game_config.lend()?.gen_remaining_words_within(
        &movegen::BoardSnapshot::new(
            board_tiles,
            game_config,
            &movegen::Vocab::bare(&lexicon.kwg),
            &empty_klv,
        ),
        Some(memory),
        |word: &[u8]| {
            // a word too long to be held in its Bites takes its tiles' bytes
            // too
            refused = refused
                || endgame::room_in(Some(memory), &mut words, 1).is_err()
                || (word.len() >= std::mem::size_of::<bites::Bites>()
                    && !memory.has_room(word.len()));
            if !refused {
                words.push(word.into());
            }
        },
    );
    if pruned.is_err() || refused {
        return Ok(None);
    }
    let mut builder = build::Builder::default();
    let bytes = match builder.build_for_game_within(game_config, &words, Some(memory)) {
        Ok(bytes) => bytes,
        Err(e) if e.is::<endgame::Refused>() => return Ok(None),
        Err(e) => return Err(wolges_err(e)),
    };
    // as many nodes as the bytes hold, and room for an empty lexicon's two
    let mut graph = kwg::Kwg(Vec::new());
    if endgame::room_in(Some(memory), &mut graph.0, (bytes.len() / 4).max(2)).is_err() {
        return Ok(None);
    }
    graph.refill_from_bytes(bytes).map_err(wolges_err)?;
    drop(builder);
    drop(words);
    Ok(Some(graph))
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

impl<K: PageKind> Page<K> {
    pub fn build_kbwg(&self, req_str: &str) -> Result<Vec<u8>, String> {
        let req = serde_json::from_str::<BuildKbwgRequest>(req_str).map_err(err_to_str)?;
        let kwg = self.kwg(&req.lexicon)?;
        let game_config = self.rules(&req.rules)?;
        if !kwg.fits_alphabet(game_config.alphabet().len()) {
            return Err(format!(
                "lexicon: has tiles the {} rules do not have",
                error::Quoted(&req.rules)
            ));
        }
        let limit = self.host.cap(req.max_memory_mb);
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare(&game_config, &[], &req.board_tiles)
            .map_err(wolges_err)?;
        let memory = limit.as_ref();
        let mut words = Vec::<bites::Bites>::new();
        let mut refused = false;
        let mut generator = game_config.lend()?;
        let pruned = generator.gen_remaining_words_within(
            &movegen::BoardSnapshot::new(
                &kibitzer.board_tiles,
                &game_config,
                &movegen::Vocab::bare(&kwg.kwg),
                &game_config.no_leaves,
            ),
            memory,
            |word: &[u8]| {
                // a word too long to be held in its Bites takes its tiles'
                // bytes too
                refused = refused
                    || endgame::room_in(memory, &mut words, 1).is_err()
                    || (word.len() >= std::mem::size_of::<bites::Bites>()
                        && memory.is_some_and(|memory| !memory.has_room(word.len())));
                if !refused {
                    words.push(word.into());
                }
            },
        );
        K::let_go_of_prune(&mut generator);
        drop(generator);
        if pruned.is_err() || refused {
            return Err(OUT_OF_MEMORY.into());
        }
        let mut builder = build::Builder::default();
        let bytes = match builder.build_for_game_within(&game_config, &words, memory) {
            Ok(bytes) => bytes,
            Err(e) if e.is::<endgame::Refused>() => return Err(OUT_OF_MEMORY.into()),
            Err(e) => return Err(wolges_err(e)),
        };
        let mut out = Vec::new();
        endgame::room_in(memory, &mut out, bytes.len()).map_err(|_| OUT_OF_MEMORY)?;
        out.extend_from_slice(bytes);
        Ok(out)
    }
}

// pruned_kwg's graph, made in graph's nodes. The words and the builder live
// only as long as the prune, and the lent generator lets go of what it pruned
// with, so nothing build-sized outlives the request
fn prune_into<K: PageKind>(
    game_config: &CachedRules<K>,
    board_tiles: &[u8],
    lexicon: &CachedKwg,
    graph: &mut Kwg,
) -> Result<(), String> {
    let mut words = Vec::<bites::Bites>::new();
    let mut generator = game_config.lend()?;
    generator
        .gen_remaining_words_within(
            &movegen::BoardSnapshot::new(
                board_tiles,
                game_config,
                &movegen::Vocab::bare(&lexicon.kwg),
                &game_config.no_leaves,
            ),
            None,
            |word: &[u8]| words.push(word.into()),
        )
        .map_err(wolges_err)?;
    K::let_go_of_prune(&mut generator);
    drop(generator);
    graph
        .refill_from_bytes(
            build::Builder::default()
                .build_for_game(game_config, &words)
                .map_err(wolges_err)?,
        )
        .map_err(wolges_err)
}

// a list written as there is room for it; once a growth is refused, each write
// after it is let go, so that the refusal makes no error to report
struct TryWriter {
    list: Vec<u8>,
    refused: bool,
}

impl std::io::Write for TryWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if !self.refused {
            if self.list.try_reserve(buf.len()).is_ok() {
                self.list.extend_from_slice(buf);
            } else {
                self.refused = true;
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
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
    let written = serde_json::to_writer(&mut writer, value);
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
    match serde_json::to_writer(&mut writer, value) {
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

fn decode_json_play(play: &kibitzer::JsonPlay) -> Result<movegen::Play, String> {
    if let kibitzer::JsonPlay::Play { word, score, .. } = play {
        if word.contains(&i8::MIN) {
            return Err("invalid blank tile".into());
        }
        if score.checked_mul(equity::SCALE).is_none() {
            return Err("score out of range".into());
        }
    }
    Ok(play.into())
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
// when the bag is empty or the move's draw empties it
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
struct InferAnswer {
    handle: u32,
    count: usize,
    leaves: Vec<WeightedLeave>,
    tiles: Vec<InferTile>, // one a tile, in tile order (0 the blank)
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

// an inference's leaves and, after an exchange, the racks its mover may hold
// now (the draw came before the tiles thrown back went in), each shared with
// the sims given them
#[derive(Clone)]
struct Inferred {
    leaves: std::sync::Arc<infer::PackedLeaves>,
    racks: Option<std::sync::Arc<infer::ExchangeRacks>>,
    // the tiles unseen after the move (a count each tile) and the tiles the
    // opponent's rack holds, as infer read them; none for an inference
    // imported without racks
    read_for: Option<(Vec<u8>, usize)>,
}

// the inferences made, by handle; a handle is never used twice
type Inferences = Made<Inferred>;

fn no_inference(handle: u32) -> String {
    format!("inference {handle}: none such, or freed")
}

// inference knows the observed play, but not the rack that made it. Check
// coordinates and tile codes before the inference scores and tallies it.
fn check_infer_play<K: PageKind>(
    rules: &CachedRules<K>,
    play: &movegen::Play,
) -> Result<(), String> {
    match play {
        movegen::Play::Exchange { tiles } => {
            let rack_size = rules.rack_size() as usize;
            if tiles.len() > rack_size {
                return Err(format!("play: at most {rack_size} tiles can be exchanged"));
            }
        }
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } => {
            let dim = rules.board_layout().dim();
            let (lanes, width) = if *down {
                (dim.cols, dim.rows)
            } else {
                (dim.rows, dim.cols)
            };
            if !(0..lanes).contains(lane)
                || !(0..width).contains(idx)
                || word.is_empty()
                || word.len() > (width - *idx) as usize
            {
                return Err("play: word is outside the board".into());
            }
            if word
                .iter()
                .any(|&tile| (tile & 0x7f) >= rules.alphabet().len())
            {
                return Err("play: tile is outside the alphabet".into());
            }
        }
    }
    Ok(())
}

impl<K: PageKind> Page<K> {
    // the leaves inferred, as InferAnswer
    pub fn infer(&self, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<InferRequest>(req_str).map_err(err_to_str)?;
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
        let play = req.play.to_play().map_err(|err| format!("play: {err}"))?;
        check_infer_play(&game_config, &play)?;
        let mut kibitzer = kibitzer::Kibitzer::new();
        kibitzer
            .prepare(&game_config, &req.rack, &req.board_tiles)
            .map_err(wolges_err)?;
        let mut move_generator = game_config.lend()?;
        let mut cached = self.infer_tables.lock().map_err(err_to_str)?;
        let tables = held_infer_tables(&mut cached, (&req.rules, &req.leave), &game_config, &klv)?;
        // after an exchange, what it carries too: the racks its mover may hold
        // now
        let exchange = matches!(play, movegen::Play::Exchange { .. });
        let mut leaves = infer::PackedLeaves::new();
        let mut carried = infer::Carried::default();
        infer::kept_leaves_carried_into_lean(
            tables,
            &mut *move_generator,
            &movegen::BoardSnapshot::new(
                &kibitzer.board_tiles,
                &game_config,
                &movegen::Vocab::bare(&kwg.kwg),
                &klv.klv,
            ),
            &req.rack,
            (&play, infer::Held::Any),
            infer::InferOptions {
                fuzz: req.fuzz,
                threads: 1,
                weigh_passes: req.weigh_passes,
            },
            (&mut leaves, exchange.then_some(&mut carried)),
        )
        .map_err(wolges_err)?;
        let racks = infer::ExchangeRacks::of(tables, &carried).map(std::sync::Arc::new);
        drop(carried);
        drop(cached);
        let placed = match &play {
            movegen::Play::Place { word, .. } if challenged_off => (word.iter())
                .filter(|&&tile| tile != 0)
                .map(|&tile| if tile & 0x80 != 0 { 0 } else { tile })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        if !placed.is_empty() {
            let mut held = infer::PackedLeaves::new();
            let mut tiles = Vec::new();
            for i in 0..leaves.len() {
                tiles.clear();
                tiles.extend_from_slice(leaves.leave(i));
                tiles.extend_from_slice(&placed);
                tiles.sort_unstable();
                held.push(&tiles, leaves.weight(i)).map_err(wolges_err)?;
            }
            leaves = held;
        }
        leaves.normalize();
        let made = inferred::Inferred {
            leaves: std::sync::Arc::new(leaves),
            racks,
        };
        let mut places = Vec::new();
        made.likeliest(req.list, &mut places);
        let listed = (places.iter())
            .map(|&i| WeightedLeave {
                tiles: made.leaves.leave(i as usize).to_vec(),
                weight: made.leaves.weight(i as usize),
            })
            .collect::<Vec<_>>();
        let count = made.leaves.len();
        // the tiles unseen after the play: those it placed are on the board,
        // but for a play challenged off
        let mut unseen = kibitzer.available_tally.clone();
        if let movegen::Play::Place { word, .. } = play
            && !challenged_off
        {
            for &tile in word.iter().filter(|&&tile| tile != 0) {
                let tile = if tile & 0x80 != 0 { 0 } else { tile as usize };
                unseen[tile] = unseen[tile].saturating_sub(1);
            }
        }
        let num_unseen = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let rack = (game_config.rack_size() as usize).min(num_unseen);
        let mut chances = Vec::new();
        made.tile_chances(&unseen, rack, (&mut chances, &mut Vec::new()));
        let tiles = (chances.into_iter())
            .map(|(held, prior)| InferTile { held, prior })
            .collect::<Vec<_>>();
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        let handle = (inferences.made.checked_add(1)).ok_or("too many inferences made")?;
        inferences.made = handle;
        inferences.live.insert(
            handle,
            Inferred {
                leaves: made.leaves,
                racks: made.racks,
                read_for: Some((unseen, rack)),
            },
        );
        drop(inferences);
        serde_json::to_string(&InferAnswer {
            handle,
            count,
            leaves: listed,
            tiles,
        })
        .map_err(err_to_str)
    }

    // an inference let go; a sim given it keeps its leaves
    pub fn infer_free(&self, handle: u32) -> Result<(), String> {
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        (inferences.live.remove(&handle))
            .map(|_| ())
            .ok_or_else(|| no_inference(handle))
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
        let Inferred { leaves, racks, .. } = (self
            .inferences
            .lock()
            .map_err(err_to_str)?
            .live
            .get(&handle))
        .cloned()
        .ok_or_else(|| no_inference(handle))?;
        let count = leaves.len();
        let tiles = (0..count).map(|i| leaves.leave(i).len()).sum::<usize>();
        let too_many = || "inference: too many leaves to export".to_string();
        let header = [
            u32::try_from(count).map_err(|_| too_many())?,
            u32::try_from(tiles).map_err(|_| too_many())?,
        ];
        let racks_len = match &racks {
            Some(racks) => (racks.weights().len().checked_mul(8))
                .and_then(|len| len.checked_add(7 + racks.pool().len()))
                .ok_or_else(too_many)?,
            None => 0,
        };
        let len = (count.checked_mul(9))
            .and_then(|len| {
                len.checked_add(tiles)?
                    .checked_add(8)?
                    .checked_add(racks_len)
            })
            .ok_or_else(too_many)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| OUT_OF_MEMORY)?;
        for n in header {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        for i in 0..count {
            let leave = leaves.leave(i);
            bytes.push(u8::try_from(leave.len()).map_err(|_| too_many())?);
        }
        for i in 0..count {
            bytes.extend_from_slice(leaves.leave(i));
        }
        for i in 0..count {
            bytes.extend_from_slice(&leaves.weight(i).to_le_bytes());
        }
        if let Some(racks) = racks {
            let small = |n: usize| u8::try_from(n).map_err(|_| too_many());
            bytes.extend_from_slice(&[1, small(racks.rack_size())?, small(racks.pool().len())?]);
            bytes.extend_from_slice(racks.pool());
            let n = u32::try_from(racks.weights().len()).map_err(|_| too_many())?;
            bytes.extend_from_slice(&n.to_le_bytes());
            for &weight in racks.weights() {
                bytes.extend_from_slice(&weight.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    // infer_export's bytes as a new inference here, its handle as infer's,
    // freed by infer_free, an exchange's racks with it where the bytes hold
    // them; bytes that do not add up are refused
    pub fn infer_import(&self, bytes: &[u8]) -> Result<u32, String> {
        let wrong = || "infer_import: the bytes do not add up".to_string();
        let (head, rest) = bytes.split_at_checked(8).ok_or_else(wrong)?;
        let (count, tiles) = head.split_at(4);
        let count = u32::from_le_bytes(count.try_into().map_err(|_| wrong())?) as usize;
        let tiles = u32::from_le_bytes(tiles.try_into().map_err(|_| wrong())?) as usize;
        let (lens, rest) = rest.split_at_checked(count).ok_or_else(wrong)?;
        let (all, rest) = rest.split_at_checked(tiles).ok_or_else(wrong)?;
        let (weights, more) = rest
            .split_at_checked(count.checked_mul(8).ok_or_else(wrong)?)
            .ok_or_else(wrong)?;
        if lens.iter().map(|&len| len as usize).sum::<usize>() != tiles {
            return Err(wrong());
        }
        // after the leaves, an exchange's racks, where the bytes go on
        let racks = match more {
            [] => None,
            [1, rack_size, num_letters, more @ ..] => {
                let (pool, more) = more
                    .split_at_checked(*num_letters as usize)
                    .ok_or_else(wrong)?;
                let (n, more) = more.split_at_checked(4).ok_or_else(wrong)?;
                let n = u32::from_le_bytes(n.try_into().map_err(|_| wrong())?) as usize;
                if Some(more.len()) != n.checked_mul(8) {
                    return Err(wrong());
                }
                let mut weights = Vec::new();
                weights.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
                weights.extend(
                    more.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|w| f64::from_le_bytes(*w)),
                );
                Some(std::sync::Arc::new(
                    infer::ExchangeRacks::from_weights(pool, *rack_size as usize, weights)
                        .map_err(|e| format!("infer_import: {e}"))?,
                ))
            }
            _ => return Err(wrong()),
        };
        let mut leaves = infer::PackedLeaves::new();
        leaves
            .try_reserve(count, tiles)
            .map_err(|_| OUT_OF_MEMORY)?;
        let mut start = 0;
        for (&len, weight) in lens.iter().zip(weights.as_chunks::<8>().0) {
            let end = start + len as usize;
            let weight = f64::from_le_bytes(*weight);
            leaves
                .push(&all[start..end], weight)
                .map_err(|e| format!("infer_import: {e}"))?;
            start = end;
        }
        let mut inferences = self.inferences.lock().map_err(err_to_str)?;
        if inferences.live.try_reserve(1).is_err() {
            return Err(OUT_OF_MEMORY.into());
        }
        let handle = (inferences.made.checked_add(1)).ok_or("too many inferences made")?;
        inferences.made = handle;
        let read_for = (racks.as_ref()).map(|racks| (racks.pool().to_vec(), racks.rack_size()));
        inferences.live.insert(
            handle,
            Inferred {
                leaves: std::sync::Arc::new(leaves),
                racks,
                read_for,
            },
        );
        Ok(handle)
    }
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
        (self
            .inferences
            .lock()
            .map_err(err_to_str)?
            .live
            .get(&handle))
        .cloned()
        .ok_or_else(|| no_inference(handle))
    }

    // what an inference says of two tiles together: the chance the opponent's
    // rack holds one or more of each (held), and the chance with the whole
    // rack dealt from the tiles unseen (prior), as InferTile says it of one
    pub fn infer_pair(&self, handle: u32, req_str: &str) -> Result<String, String> {
        let req = serde_json::from_str::<InferPairRequest>(req_str).map_err(err_to_str)?;
        let inference = self.inference_of(handle)?;
        let missing = || "infer_pair: this inference was imported without its tiles unseen";
        let unseen = match req.unseen {
            Some(unseen) => unseen,
            None => (inference.read_for.as_ref().ok_or_else(missing))?.0.clone(),
        };
        let rack = match req.rack {
            Some(rack) => rack,
            None => (inference.read_for.as_ref().ok_or_else(missing))?.1,
        };
        let (a, b) = (req.tiles[0] as usize, req.tiles[1] as usize);
        let (held, prior) = inferred::Inferred {
            leaves: inference.leaves,
            racks: inference.racks,
        }
        .pair_chance(&unseen, rack, (a, b), &mut Vec::new())
        .map_err(wolges_err)?;
        serde_json::to_string(&InferTile { held, prior }).map_err(err_to_str)
    }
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
        let req = serde_json::from_str::<InferLeaveRequest>(req_str).map_err(err_to_str)?;
        let inference = self.inference_of(handle)?;
        let unseen = match req.unseen {
            Some(unseen) => unseen,
            None => (inference.read_for.as_ref())
                .ok_or("infer_leave: this inference was imported without its tiles unseen")?
                .0
                .clone(),
        };
        let made = inferred::Inferred {
            leaves: inference.leaves,
            racks: inference.racks,
        };
        let found = made.find_leave(&req.tiles, &unseen, (&mut Vec::new(), &mut Vec::new()));
        let within = made.within(&req.tiles, &mut Vec::new());
        let (weight, reason) = match found {
            inferred::LeaveFound::Weight(weight) => (Some(weight), None),
            inferred::LeaveFound::CannotBeMade => (None, Some("cannot be made")),
            inferred::LeaveFound::WrongSize => (None, Some("wrong size")),
            inferred::LeaveFound::ZeroWeight => (None, Some("weight 0")),
        };
        serde_json::to_string(&InferLeave {
            weight,
            reason,
            within,
        })
        .map_err(err_to_str)
    }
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
                let held = (self
                    .inferences
                    .lock()
                    .map_err(err_to_str)?
                    .live
                    .get(&handle))
                .cloned()
                .ok_or_else(|| format!("inferred: {}", no_inference(handle)))?;
                Some((
                    handle,
                    inferred::Inferred {
                        leaves: held.leaves,
                        racks: held.racks,
                    },
                ))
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
struct ThreatPlay<'a> {
    #[serde(flatten)]
    play: kibitzer::JsonPlayRef<'a>,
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
    list_ms: f64,       // listing every play's time, which ms cannot cut
    exact: bool,
    walked: f64,
    plays: P,
    squares: S, // row by row; null where a tile is
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    out_of_memory: bool,
}

// a question's answer as threats answers it
fn threats_answer<'a, 'b>(
    answer: &'a threats::ThreatsAnswer<'b>,
    (rows, cols): (usize, usize),
) -> ThreatsAnswer<ThreatPlaysJson<'a, 'b>, ThreatSquaresJson<'a, 'b>> {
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
        plays: ThreatPlaysJson(&answer.plays),
        squares: ThreatSquaresJson {
            squares: &answer.squares,
            rows,
            cols,
        },
        out_of_memory: answer.out_of_memory,
    }
}

struct ThreatPlaysJson<'a, 'b>(&'a threats::ThreatPlays<'b>);

impl serde::Serialize for ThreatPlaysJson<'_, '_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|play| ThreatPlay {
            tiles: play.tiles,
            chance: play.chance,
            play: kibitzer::JsonPlayRef::Play {
                down: play.down,
                lane: play.lane,
                idx: play.idx,
                word: play.word,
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
        let kwg = (self
            .kwgs
            .read()
            .map_err(err_to_str)?
            .get(&req.lexicon)
            .cloned())
        .ok_or("missing kwg")?;
        let game_config = (self
            .rules
            .read()
            .map_err(err_to_str)?
            .get(&req.rules)
            .cloned())
        .ok_or("missing game_config")?;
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
            .prepare(&game_config, &req.rack, &req.board_tiles)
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

    // the racks made, then the question answered in one go as once does
    fn once(
        &mut self,
        (deadline, square): (Option<f64>, Option<[usize; 2]>),
        now: &impl Fn() -> f64,
    ) -> Result<String, String> {
        let rules = self.game_config.clone();
        self.answered(|question, tables| {
            question.make_racks(None, now).map_err(wolges_err)?;
            let answer = (question.once(tables, (deadline, square), now)).map_err(wolges_err)?;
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
    match try_json_kept(rules, &threats_answer(&answer, size))? {
        Some(json) => Ok(json),
        None => {
            answer.plays.clear();
            answer.out_of_memory = true;
            json_in_kept_room(rules, &threats_answer(&answer, size))
        }
    }
}

// a time to run, as a request's ms gives it: a deadline from now
fn threats_deadline(ms: Option<f64>, now: &impl Fn() -> f64) -> Result<Option<f64>, String> {
    match ms {
        Some(ms) if ms >= 0.0 && ms.is_finite() => Ok(Some(now() + ms)),
        Some(ms) => Err(format!("ms: {ms} is not a time to run")),
        None => Ok(None),
    }
}

impl<K: PageKind> Page<K> {
    // threats in one call: listing every play counts against ms, the racks
    // counted exactly in half of what is left and drawn in the rest
    pub fn threats(&self, req_str: &str) -> Result<String, String> {
        let now = self.host.now;
        let req = serde_json::from_str::<ThreatsRequest>(req_str).map_err(err_to_str)?;
        let deadline = threats_deadline(req.ms, &now)?;
        let square = req.square;
        let mut threats = self.threats_made(req)?;
        threats.once((deadline, square), &now)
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
// (else as many as threats_new was asked for)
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
        let deadline = threats_deadline(req.ms, &now)?;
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

impl<K: PageKind> Page<K> {
    pub fn shortlist_new(&self, req_str: &str) -> Result<u32, String> {
        let mut req = serde_json::from_str::<NewRequest>(req_str).map_err(err_to_str)?;
        let rules = (self.rules.read().map_err(err_to_str)?)
            .get(&req.rules)
            .cloned()
            .ok_or("missing game_config")?;
        let kwg = (self.kwgs.read().map_err(err_to_str)?)
            .get(&req.lexicon)
            .cloned()
            .ok_or("missing kwg")?;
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
            .prepare(&rules, &req.rack, &req.board)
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
                let play = requested.to_play()?;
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
        struct Plays<'a>(&'a [movegen::Play]);
        impl serde::Serialize for Plays<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().map(kibitzer::JsonPlayRef::from))
            }
        }
        let shortlist = self.shortlist(handle)?;
        let shortlist = shortlist.lock().map_err(err_to_str)?;
        try_json_kept(&shortlist.rules, &Plays(&shortlist.plays))?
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
    fn to_play(&self) -> Result<movegen::Play, String> {
        decode_json_play(&match self {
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
    shortlist: Option<Shared<K>>,
    game_config: std::sync::Arc<CachedRules<K>>,
    kwg: std::sync::Arc<CachedKwg>,
    klv: std::sync::Arc<CachedKlv>,
    sim: sim::Sim<'static, kwg::Node24, kwg::Node24, K::Moves, true>,
    turn: usize,
    memory: Option<endgame::MemoryLimit>,
    order: Vec<(u64, usize, bool)>,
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
        let play = sim_play.to_play()?;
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
                candidates: SimCandidatesJson {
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
struct SimCandidatesJson<'a> {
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

impl serde::Serialize for SimCandidatesJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.candidates.iter().map(|c| SimCandidateReport {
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
            play: (!self.compact || c.id.is_none()).then(|| kibitzer::JsonPlayRefWithEquity {
                equity: c.static_equity,
                play: c.play.into(),
            }),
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
struct SimCandidateReport<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    static_equity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    play: Option<kibitzer::JsonPlayRefWithEquity<'a>>,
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
struct SimReport<'a> {
    iterations: u64,
    stepped: u64,
    stopped: &'static str,
    noise_z: Option<f64>,
    progress: SimProgress,
    candidates: SimCandidatesJson<'a>,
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
        let req = serde_json::from_str::<SimNewRequest>(req_str).map_err(err_to_str)?;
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
            .prepare(&game_config, &req.rack, &req.board_tiles)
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
        let kwg = if !req.pruned && prune::pays(&game_config, board_tiles, mover, 1) {
            match &memory {
                None => self.late_kwg(&req.lexicon, &req.rules, &game_config, board_tiles, &kwg)?,
                // under a cap, pruned within it, not held for later sims, and
                // the lexicon's own where it has not room (the late graph is
                // for speed alone)
                Some(memory) => match pruned_graph_within(&game_config, board_tiles, &kwg, memory)?
                {
                    Some(graph) => std::sync::Arc::new(CachedKwg::new(graph)),
                    None => kwg,
                },
            }
        } else {
            kwg
        };
        let seed = req.seed.map_or_else(random_seed, Ok)?;
        // the lexicon the opponent knows: the sim's graph pruned for the
        // board, without the words it does not know
        let theirs = if req.opponent_unknown.is_empty() {
            None
        } else {
            // the words taken as given: one the lexicon lacks matches nothing
            let unknown = (req.opponent_unknown.iter())
                .map(|word| word[..].into())
                .collect::<Vec<bites::Bites>>();
            let empty_klv = Klv::empty().map_err(wolges_err)?;
            let (mut words, mut builder) = (Vec::new(), build::Builder::default());
            let bytes = prune::pruned_bytes_without(
                &mut *game_config.lend()?,
                &movegen::BoardSnapshot::new(
                    board_tiles,
                    &game_config,
                    &movegen::Vocab::bare(&kwg.kwg),
                    &empty_klv,
                ),
                memory.as_ref(),
                &mut words,
                &mut builder,
                &unknown,
            )
            .map_err(wolges_err)?
            .ok_or(OUT_OF_MEMORY)?;
            let mut graph = kwg::Kwg(Vec::new());
            if endgame::room_in(memory.as_ref(), &mut graph.0, (bytes.len() / 4).max(2)).is_err() {
                return Err(OUT_OF_MEMORY.into());
            }
            graph.refill_from_bytes(bytes).map_err(wolges_err)?;
            Some(std::sync::Arc::new(graph))
        };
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
                theirs: theirs.as_ref(),
                pruned: true,
                random: req.compare_random,
            },
        )
        .map_err(wolges_err)?;
        let sim = Sim {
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
        // the play to compare against, checked before any step
        let against = sim.stream_of(
            ("against", req.against.as_ref()),
            ("against_id", req.against_id),
        )?;
        let prune = match &pruning {
            Some(pruning) => move_picker::Prune::Every(pruning),
            None => move_picker::Prune::Off,
        };
        let stepped = (sim.sim)
            .step::<true>(
                (iterations, prune, sim.memory.clone()),
                (None, until),
                || deadline.is_some_and(|deadline| now() >= deadline),
                &mut |_, _| Ok(std::time::Duration::ZERO),
            )
            .map_err(wolges_err)?;
        sim.report(stepped, (against, req.prune_z), req.compact)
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
        let (rolled, left, stop) = (sim.sim)
            .top_up(stream, req.iterations.unwrap_or(u64::MAX), || {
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
struct SimChanged {
    play: kibitzer::JsonPlayWithEquity,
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
        let mut answer = Vec::with_capacity(held.len());
        for held in held {
            let (stream, was) = match sim.sim.find(&held) {
                Some((stream, state)) => (Some(stream), state.name()),
                None => (None, "absent"),
            };
            let play = (&held.play, held.challenged_off, held.static_equity);
            sim.sim.change_at(&change, stream, None, play);
            answer.push(SimChanged {
                play: kibitzer::JsonPlayWithEquity {
                    equity: held.static_equity,
                    play: (&held.play).into(),
                },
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
struct SimCompared<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u32>,
    play: kibitzer::JsonPlayRefWithEquity<'a>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    challenged_off: bool,
    win: SimDiff,
    equity: SimDiff,
}

// sim_compare's answer: the z a change must pass, and each candidate of the
// first sim the second holds too, in the first's order
#[derive(serde::Serialize)]
struct SimComparison<'a> {
    noise_z: f64,
    candidates: SimComparedJson<'a>,
}

// sim_compare's candidates, each as SimCompared, written from the two sims
struct SimComparedJson<'a> {
    ours: &'a [move_picker::OpenCandidate<'a>],
    theirs: &'a [move_picker::OpenCandidate<'a>],
    noise_z: f64,
}

impl serde::Serialize for SimComparedJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let noise_z = self.noise_z;
        serializer.collect_seq(
            sim::shared(self.ours, self.theirs).map(|(c, o)| SimCompared {
                id: c.id,
                play: kibitzer::JsonPlayRefWithEquity {
                    equity: c.static_equity,
                    play: c.play.into(),
                },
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
            candidates: SimComparedJson {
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

#[cfg(test)]
mod tests {
    use super::*;

    type Kind = Words;
    type Rules = CachedRules<Kind>;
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
        sent(serde_json::json!({"list": 0, "weigh_passes": false}), given)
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
            "play":bad, "fuzz":3.0, "list":0, "weigh_passes":false,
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
            .to_play()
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
        // every leave inferred, the handle freed
        let ask = |leave: &str, (lexicon, rules): (&str, &str)| {
            let answer = report(
                &page().infer(&infer_request(&format!(
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"{lexicon}","leave":"{leave}","rules":"{rules}","play":{LATE_CATS},"fuzz":{},"list":{}}}"#,
                    infer_board(),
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
            serde_json::json!({"handle": handle, "count": 0, "leaves": [], "tiles": tiles})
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
                    r#"{{"rack":[{S},{E},{A},{T}],"board":{},"lexicon":"tiny-infer-pass","leave":"noleave","rules":"CrosswordGame","play":{PASS},"fuzz":{},"list":0{more}}}"#,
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
        let leaves = page().inferences.lock().unwrap().live[&handle]
            .leaves
            .clone();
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
        let inferred = page().inferences.lock().unwrap().live[&handle].clone();
        let whole = inferred.racks.clone().unwrap();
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
        let imported = page().inferences.lock().unwrap().live[&again]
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
        // late graphs, each pruned again in the one held, on boards that do
        // not only add tiles to the board before
        page().forget_late_kwg("tiny-pruned-again").unwrap();
        for board_tiles in &boards {
            let late = page()
                .late_kwg(
                    "tiny-pruned-again",
                    "CrosswordGame",
                    &game_config,
                    board_tiles,
                    &kwg,
                )
                .unwrap();
            assert!(fields(&late.kwg) == anew(board_tiles));
        }
        page().forget_late_kwg("tiny-pruned-again").unwrap();
        // graphs pruned one after another
        for board_tiles in &boards {
            let graph = pruned_kwg(&game_config, board_tiles, &kwg).unwrap();
            assert!(fields(&graph) == anew(board_tiles));
        }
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
        let late = |board_tiles: &[u8]| {
            page()
                .late_kwg(
                    "tiny-sim-added",
                    "CrosswordGame",
                    &game_config,
                    board_tiles,
                    &kwg,
                )
                .unwrap()
        };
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

    // ms run out (a clock moving a whole ms each read, read after each rack):
    // the half of 34 ms left after the listing is gone once 16 racks are
    // counted, the likeliest first: the 7 with one S (2 ways in 36 each), then
    // of those dealt 1 way,
    // in tile order, the one with no S and 8 with two. They hold 23/36 of the
    // chance and the plays 22/36 of it. Then 16 racks are drawn from the 13
    // left, each with two S, so each play's chance is estimated at 22/36 plus
    // the 13/36 left: 35/36, as an unbiased estimate must be here. The same
    // seed draws the same racks.
    #[test]
    fn threats_count_the_likeliest_racks_then_draw_from_the_rest() {
        let unseen = [S, S, B, D, F, G, H, I, J];
        let rack = [0, 0, I, I, I, I, I];
        tiny_lexicon("tiny-threats");
        let req = threats_request(&format!(
            r#"{{"rack":{},"board":{},"lexicon":"tiny-threats","rules":"CrosswordGame","ms":34,"seed":7}}"#,
            serde_json::to_string(&rack).unwrap(),
            threats_board(&unseen, &rack),
        ));
        let ask = || {
            let answer = timed(|| page().threats(&req)).unwrap();
            assert_eq!(
                NOW.get()[0],
                35.0,
                "read when asked, listing, listed, then after each rack counted and drawn"
            );
            serde_json::from_str::<serde_json::Value>(&answer).unwrap()
        };
        let answer = ask();
        assert_eq!(answer["exact"], false);
        assert_eq!(answer["list_ms"], 1.0);
        assert_near(&answer["covered"], 23.0 / 36.0);
        assert_eq!(answer["samples"], 16);
        assert_eq!(answer["racks"], 29);
        for play in answer["plays"].as_array().unwrap() {
            assert_near(&play["chance"], 35.0 / 36.0);
        }
        for (_, _, square) in threat_squares(&answer) {
            assert_near(&square["chance"], 35.0 / 36.0);
        }
        assert_eq!(ask(), answer);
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
        assert_near(&first["covered"], 23.0 / 36.0);
        assert_eq!(first["samples"], 16);
        for play in first["plays"].as_array().unwrap() {
            assert_near(&play["chance"], 35.0 / 36.0);
        }
        let mut last = step("");
        assert_eq!(last["exact"], true);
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
