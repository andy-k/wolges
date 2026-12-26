// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    bites, build, endgame, equity, error, fash, game_config,
    game_kind::{GameKind, ScorerOf, Words},
    game_state, infer, interned, kibitzer, klv, kwg, move_filter, move_picker,
    movegen::{self, Moves as _},
    play_scorer::Scores as _,
    prune, simmer,
};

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
    // the inference tables of the rules and the leave table infer was last
    // asked about, made by the first infer to need them. One set at a time, as
    // a set holds two numbers for each multiset of up to a rack's tiles: infer
    // asked about other rules or another table makes its own in their place,
    // and the table loaded again or evicted takes them along
    infer_tables: std::sync::Mutex<Option<HeldInfer>>,
    draw_values: std::sync::Mutex<DrawValueRoom>,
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
            infer_tables: Default::default(),
            draw_values: std::sync::Mutex::new((
                simmer::DrawValueRoom::empty(),
                Vec::new(),
                Vec::new(),
            )),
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
        let mut kwgs = self.kwgs.write().map_err(err_to_str)?;
        Ok(kwgs.remove(key).is_some())
    }

    // Same, for a leave-value table. See evict_kwg.
    pub fn evict_klv(&self, key: &str) -> Result<bool, String> {
        self.forget_infer_tables(key)?;
        let mut klvs = self.klvs.write().map_err(err_to_str)?;
        Ok(klvs.remove(key).is_some())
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

    fn report(answer: &str) -> serde_json::Value {
        serde_json::from_str(answer).unwrap()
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

    // f run with this thread's room set so that its growth past bytes is
    // refused; every other thread allocates as before
    fn refusing_from<T>(bytes: usize, f: impl FnOnce() -> T) -> T {
        let room = ROOM.replace(bytes.min(usize::MAX - 1));
        let answer = f();
        ROOM.set(room);
        answer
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
}
