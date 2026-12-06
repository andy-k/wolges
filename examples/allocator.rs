// Copyright (C) 2020-2026 Andy Kurnia.

#![cfg(test)]

// the tests that need the allocator to themselves: one #[global_allocator]
// for them all, each feature of it on the test's own thread (the tests run
// side by side): room past what the thread holds, refusing the nth request,
// and each block's layout checked when it is freed

use std::alloc::{GlobalAlloc, Layout, System};

thread_local! {
    static HELD: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    static ROOM: std::cell::Cell<Option<isize>> = const { std::cell::Cell::new(None) };
    static COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REFUSE_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static REFUSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LARGEST: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAYOUTS: std::cell::RefCell<Option<Layouts>> = const { std::cell::RefCell::new(None) };
}

// while checking_layouts runs on this thread: each block it was given, by
// its address, with its size and alignment; and each block freed with
// another (as given, then as freed)
struct Layouts {
    live: wolges::fash::MyHashMap<usize, (usize, usize)>,
    mismatches: Vec<(usize, usize, usize, usize)>,
}

// counts a request for size bytes on this thread, refusing it where
// refusing_at says, or where growing by grow would pass the thread's room
fn refused(size: usize, grow: usize) -> bool {
    let Ok(n) = COUNT.try_with(|count| count.replace(count.get().wrapping_add(1))) else {
        return false;
    };
    let _ = LARGEST.try_with(|largest| {
        if size > largest.get().0 {
            largest.set((size, n));
        }
    });
    if REFUSE_AT.try_with(|at| at.get() == n).unwrap_or(false) {
        let _ = REFUSED.try_with(|refused| refused.set(refused.get().wrapping_add(1)));
        return true;
    }
    let held = HELD.try_with(std::cell::Cell::get).unwrap_or(0);
    let room = ROOM.try_with(std::cell::Cell::get).ok().flatten();
    room.is_some_and(|room| held.saturating_add_unsigned(grow) > room)
}

fn held(delta: isize) {
    let _ = HELD.try_with(|held| held.set(held.get().wrapping_add(delta)));
}

// f's answer, with no room past what this thread holds now
fn refusing<T>(f: impl FnOnce() -> T) -> T {
    let was = ROOM.with(|room| room.replace(Some(HELD.with(std::cell::Cell::get))));
    let answer = f();
    ROOM.with(|room| room.set(was));
    answer
}

// f's answer, and how many requests into it its largest came
fn largest_in<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let start = COUNT.with(|count| count.get());
    LARGEST.with(|largest| largest.set((0, 0)));
    let answer = f();
    (answer, LARGEST.with(|largest| largest.get().1) - start)
}

// f's answer, its request this many in refused, and how many it had refused
fn refusing_at<T>(nth: usize, f: impl FnOnce() -> T) -> (T, usize) {
    REFUSED.with(|refused| refused.set(0));
    REFUSE_AT.with(|at| at.set(COUNT.with(|count| count.get()) + nth));
    let answer = f();
    REFUSE_AT.with(|at| at.set(usize::MAX));
    (answer, REFUSED.with(|refused| refused.get()))
}

// f on this thread's layouts, when checking_layouts runs; not while this
// thread is already inside (the layouts' own allocations)
fn with_layouts(f: impl FnOnce(&mut Layouts)) {
    let Ok(false) = BUSY.try_with(|busy| busy.replace(true)) else {
        return;
    };
    let _ = LAYOUTS.try_with(|layouts| {
        if let Ok(mut layouts) = layouts.try_borrow_mut()
            && let Some(layouts) = layouts.as_mut()
        {
            f(layouts);
        }
    });
    let _ = BUSY.try_with(|busy| busy.set(false));
}

// f's answer, and each block given on this thread while it ran that was
// freed with another layout (as given, then as freed)
fn checking_layouts<T>(f: impl FnOnce() -> T) -> (T, Vec<(usize, usize, usize, usize)>) {
    let layouts = Layouts {
        live: Default::default(),
        mismatches: Vec::new(),
    };
    BUSY.with(|busy| busy.set(true));
    LAYOUTS.with(|cell| *cell.borrow_mut() = Some(layouts));
    BUSY.with(|busy| busy.set(false));
    let answer = f();
    BUSY.with(|busy| busy.set(true));
    let layouts = LAYOUTS.with(|cell| cell.borrow_mut().take());
    let mismatches = layouts
        .map(|layouts| layouts.mismatches)
        .unwrap_or_default();
    BUSY.with(|busy| busy.set(false));
    (answer, mismatches)
}

fn given(p: *mut u8, layout: Layout) {
    if !p.is_null() {
        held(layout.size() as isize);
        with_layouts(|layouts| {
            layouts
                .live
                .insert(p as usize, (layout.size(), layout.align()));
        });
    }
}

fn freed(p: *mut u8, layout: Layout) {
    held(-(layout.size() as isize));
    with_layouts(|layouts| {
        if let Some((size, align)) = layouts.live.remove(&(p as usize))
            && (size != layout.size() || align != layout.align())
        {
            layouts
                .mismatches
                .push((size, align, layout.size(), layout.align()));
        }
    });
}

struct Watching;

// safety: all allocations use System. The refusal and accounting only track
// sizes. A refused realloc leaves the original allocation in place.
// Refusing is answering null, which the contract allows; nothing here
// unwinds (the thread locals are reached by try_with, the layouts by
// try_borrow_mut), and the layouts' own blocks are made with BUSY set, so
// they come back to System without being looked at again.
unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size(), layout.size()) {
            return std::ptr::null_mut();
        }
        // safety: the caller supplies a valid, nonzero allocation layout.
        let p = unsafe { System.alloc(layout) };
        given(p, layout);
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size(), layout.size()) {
            return std::ptr::null_mut();
        }
        // safety: the caller supplies a valid, nonzero allocation layout.
        let p = unsafe { System.alloc_zeroed(layout) };
        given(p, layout);
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        freed(p, layout);
        // safety: the caller passes a live allocation from System and its layout.
        unsafe { System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if refused(new_size, new_size.saturating_sub(layout.size())) {
            return std::ptr::null_mut();
        }
        // safety: forward the live System allocation, layout, and valid size.
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            freed(p, layout);
            if let Ok(grown) = Layout::from_size_align(new_size, layout.align()) {
                given(q, grown);
            }
        }
        q
    }
}

#[global_allocator]
static WATCHING: Watching = Watching;

mod pool {
    use super::*;
    use wolges::{alphabet, bites, build, game_config, klv, kwg, movegen};

    fn test_kad(
        gc: &game_config::GameConfig,
        test_words: &[&str],
    ) -> std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut word_buf = Vec::new();
        let mut words = Vec::<bites::Bites>::with_capacity(test_words.len());
        for w in test_words {
            reader.set_word(w, &mut word_buf).unwrap();
            word_buf.sort_unstable();
            words.push(word_buf[..].into());
        }
        words.sort_unstable();
        words.dedup();
        std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::DawgOnly,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        )
    }

    fn test_kwg(test_words: &[&str]) -> std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        let gc = game_config::make_english_game_config();
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut word_buf = Vec::new();
        let mut words = Vec::<bites::Bites>::with_capacity(test_words.len());
        for w in test_words {
            reader.set_word(w, &mut word_buf).unwrap();
            words.push(word_buf[..].into());
        }
        words.sort_unstable();
        words.dedup();
        std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        )
    }

    fn tiles(alphabet: &alphabet::Alphabet, rack_str: &str) -> Vec<u8> {
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let sb = rack_str.as_bytes();
        let mut rack = Vec::new();
        let mut ix = 0;
        while ix < sb.len() {
            let (tile, next_ix) = reader.next_tile(sb, ix).unwrap();
            rack.push(tile);
            ix = next_ix;
        }
        rack
    }

    const WORDS: &[&str] = &["AT", "CAT", "CATS", "SCAT", "ACT", "ACTS", "TA", "TAS"];

    fn a_pool_walk_with_no_room_answers_out_of_memory(
        gc: &game_config::GameConfig,
        words: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    ) {
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let dim = gc.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let vocab_view = wolges::movegen::Vocab::bare(words).with_tables(None);
        let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, gc, &vocab_view, &klv);
        let pool = tiles(gc.alphabet(), "AACSTT?");
        let mut generator = movegen::KurniaMoveGenerator::new(gc);
        let mut count = 0usize;
        let mut counted = |_, _, _, _: &[u8], _| count += 1;
        let all = !0u128;
        generator.pool_plays_window(
            &board_snapshot,
            &pool,
            (all, all),
            0..u64::MAX,
            None,
            &mut counted,
        );
        assert!(count > 0);
        assert!(!generator.out_of_memory());
        count = 0;
        let mut fresh = movegen::KurniaMoveGenerator::new(gc);
        let mut counted = |_, _, _, _: &[u8], _| count += 1;
        refusing(|| {
            fresh.pool_plays_window(
                &board_snapshot,
                &pool,
                (all, all),
                0..u64::MAX,
                None,
                &mut counted,
            )
        });
        assert!(fresh.out_of_memory());
        assert_eq!(count, 0);
    }

    #[test]
    fn a_jumbled_pool_walk_with_no_room_answers_out_of_memory() {
        let gc = game_config::make_jumbled_english_game_config();
        a_pool_walk_with_no_room_answers_out_of_memory(&gc, &test_kad(&gc, WORDS));
    }

    #[test]
    fn a_classic_pool_walk_with_no_room_answers_out_of_memory() {
        let gc = game_config::make_english_game_config();
        a_pool_walk_with_no_room_answers_out_of_memory(&gc, &test_kwg(WORDS));
    }

    fn offered_every_way(
        generator: &mut movegen::KurniaMoveGenerator,
        board_snapshot: &movegen::BoardSnapshot<'_, kwg::Node24, kwg::Node24>,
        rack: &[u8],
    ) -> (usize, usize, bool) {
        let mut offered = 0usize;
        generator
            .gen_moves_filtered_lean(
                &movegen::GenMovesParams {
                    board_snapshot,
                    rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: 0,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                },
                movegen::PlacePredicate::Dyn(&mut |_, _, _, _, _| {
                    offered += 1;
                    true
                }),
                klv::AdjustLeave::Identity,
                movegen::EquityPredicate::AcceptAll,
            )
            .unwrap();
        (offered, generator.plays.len(), generator.out_of_memory())
    }

    fn a_generation_with_no_room_to_keep_stops_at_once(
        gc: &game_config::GameConfig,
        words: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    ) {
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let dim = gc.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let vocab_view = wolges::movegen::Vocab::bare(words).with_tables(None);
        let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, gc, &vocab_view, &klv);
        let rack = tiles(gc.alphabet(), "AACSTT?");
        let mut generator = movegen::KurniaMoveGenerator::new(gc);
        let all = offered_every_way(&mut generator, &board_snapshot, &rack);
        assert!(all.0 > 1 && all.1 > 0 && !all.2, "{all:?}");
        generator.plays = Vec::new();
        assert_eq!(
            refusing(|| offered_every_way(&mut generator, &board_snapshot, &rack)),
            (1, 0, true)
        );
        assert_eq!(
            offered_every_way(&mut generator, &board_snapshot, &rack),
            all
        );
    }

    #[test]
    fn a_jumbled_generation_with_no_room_to_keep_stops_at_once() {
        let gc = game_config::make_jumbled_english_game_config();
        a_generation_with_no_room_to_keep_stops_at_once(&gc, &test_kad(&gc, WORDS));
    }

    #[test]
    fn a_classic_generation_with_no_room_to_keep_stops_at_once() {
        let gc = game_config::make_english_game_config();
        a_generation_with_no_room_to_keep_stops_at_once(&gc, &test_kwg(WORDS));
    }
}

mod growth {
    use super::*;
    use wolges::{
        alphabet, anagrams, bites, build, endgame, equity, game_config, klv, kwg, movegen,
    };

    fn test_kwg(
        gc: &game_config::GameConfig,
        content: build::BuildContent,
        test_words: &[&str],
    ) -> kwg::Kwg<kwg::Node24> {
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let mut word_buf = Vec::new();
        let mut words = Vec::<bites::Bites>::with_capacity(test_words.len());
        for w in test_words {
            reader.set_word(w, &mut word_buf).unwrap();
            if matches!(content, build::BuildContent::DawgOnly) {
                word_buf.sort_unstable();
            }
            words.push(word_buf[..].into());
        }
        words.sort_unstable();
        words.dedup();
        kwg::kbwg_from_bytes_alloc(
            build::build(
                content,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
            .unwrap()
            .to_vec(),
            false,
        )
        .unwrap()
    }

    fn parse_test_rack(alphabet: &alphabet::Alphabet, rack_str: &str) -> Vec<u8> {
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let sb = rack_str.as_bytes();
        let mut rack = Vec::new();
        let mut ix = 0;
        while ix < sb.len() {
            let (tile, next_ix) = reader.next_tile(sb, ix).unwrap();
            rack.push(tile);
            ix = next_ix;
        }
        rack
    }

    const ENDGAME_WORDS: [&str; 19] = [
        "AA", "AB", "AH", "AT", "BA", "HA", "TA", "AAH", "ABA", "BAA", "BAT", "TAB", "TAT", "HAT",
        "THAT", "AAHS", "BATH", "HAH", "AAL",
    ];

    // a board with BAT across its center
    fn endgame_board(gc: &game_config::GameConfig) -> Vec<u8> {
        let dim = gc.board_layout().dim();
        let mut board = vec![0u8; dim.rows as usize * dim.cols as usize];
        let center = 7 * dim.cols as usize + 6;
        board[center..center + 3].copy_from_slice(&parse_test_rack(gc.alphabet(), "BAT"));
        board
    }

    const NO_MEMORY_LIMIT: endgame::Limits = endgame::Limits {
        memory: Some(endgame::MemoryLimit {
            bytes: usize::MAX,
            held: || 0,
            reserved: None,
        }),
        time: None,
        states: None,
        clock: None,
        stop: None,
    };

    #[test]
    fn an_endgame_solve_refused_its_largest_growth_answers_as_before() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(test_kwg(&gc, build::BuildContent::Gaddawg, &ENDGAME_WORDS));
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let board = endgame_board(&gc);
        let racks = ["AAHST", "ABHLT"].map(|rack| parse_test_rack(gc.alphabet(), rack));
        let solve = || {
            let vocab = wolges::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs =
                endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &vocab).unwrap();
            egs.init(&board, [&racks[0], &racks[1]]);
            let solved = egs.solve_within(0, &NO_MEMORY_LIMIT, &mut None).unwrap();
            (solved.value, solved.exact, solved.out_of_memory)
        };
        let (want, largest) = largest_in(solve);
        assert!(want.1);
        let (answer, refused) = refusing_at(largest, solve);
        assert_eq!(refused, 1);
        assert_eq!(answer, want);
    }

    #[test]
    fn a_bag_search_refused_its_largest_growth_answers_as_before() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(test_kwg(&gc, build::BuildContent::Gaddawg, &ENDGAME_WORDS));
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let board = endgame_board(&gc);
        let rack = parse_test_rack(gc.alphabet(), "AAH");
        let mut unseen = vec![0u8; gc.alphabet().len() as usize];
        for tile in parse_test_rack(gc.alphabet(), "AABHLT") {
            unseen[tile as usize] += 1;
        }
        let solve = || {
            let vocab = wolges::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs =
                endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let result = egs
                .solve_peg(
                    endgame::PegBagPosition {
                        mover: 0,
                        board: board.clone(),
                        mover_rack: rack.clone(),
                        unseen_tally: unseen.clone(),
                        bag_size: 1,
                        score_diff: equity::Equity::ZERO,
                        scoreless: [0, 0],
                        exchanges: [0, 0],
                        model: endgame::PegModel::RandomDraws,
                        opponent_known: Vec::new(),
                    },
                    endgame::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: endgame::PegBagRoots::Every,
                    },
                    &NO_MEMORY_LIMIT,
                    1,
                    &[],
                )
                .unwrap()
                .ok()
                .unwrap();
            let answer = (result.win_pct, result.expected_margin);
            (answer, result.exact, result.out_of_memory)
        };
        let (want, largest) = largest_in(solve);
        assert!(want.1);
        let (answer, refused) = refusing_at(largest, solve);
        assert_eq!(refused, 1);
        assert_eq!(answer, want);
    }

    #[test]
    fn a_jumbled_generation_refused_its_largest_growth_says_so() {
        let gc = game_config::make_jumbled_english_game_config();
        let letters = b"ACENRST";
        let mut words = vec![String::new()];
        for _ in 0..gc.rack_size() {
            let longer = (words.iter())
                .flat_map(|word| {
                    let from = (letters.iter())
                        .position(|&l| word.as_bytes().last().is_some_and(|&w| w == l))
                        .unwrap_or(0);
                    letters[from..]
                        .iter()
                        .map(move |&l| format!("{word}{}", l as char))
                })
                .collect::<Vec<_>>();
            words.extend(longer);
            words.sort_unstable();
            words.dedup();
        }
        let words = (words.iter())
            .filter(|word| word.len() >= 2)
            .map(String::as_str)
            .collect::<Vec<_>>();
        let kwg = std::sync::Arc::new(test_kwg(&gc, build::BuildContent::DawgOnly, &words));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let dim = gc.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let vocab_view = wolges::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, &gc, &vocab_view, &klv);
        let pool = parse_test_rack(gc.alphabet(), "AACCEENNRRSSTT??");
        let plays = || {
            let mut generator = movegen::KurniaMoveGenerator::new(&gc);
            let mut count = 0usize;
            generator.pool_plays(&board_snapshot, &pool, |_, _, _, _, _| count += 1);
            (count, generator.out_of_memory())
        };
        let ((all, refused), largest) = largest_in(plays);
        assert!(all > 0);
        assert!(!refused);
        let ((some, refused), refusals) = refusing_at(largest, plays);
        assert_eq!(refusals, 1);
        assert!(refused);
        assert!(some < all, "{some} {all}");
        assert_eq!(plays(), (all, false));
    }
}

mod bites_freed {
    use super::*;
    use wolges::bites;

    #[test]
    fn a_heap_bites_is_freed_with_the_size_it_asked_for() {
        let ((), seen) = checking_layouts(heap_bites_made_and_freed);
        assert!(
            seen.is_empty(),
            "freed with a layout it was not allocated with: {seen:?}"
        );
    }

    fn heap_bites_made_and_freed() {
        for len in [16usize, 17, 23, 30, 31, 64, 255, 4096] {
            let src = vec![7u8; len];
            let b: bites::Bites = src[..].into();
            assert_eq!(b.len(), len);
            assert!(b.iter().all(|&x| x == 7));
            drop(b);
        }

        let src = [3u8; 40];
        let a: bites::Bites = src[..].into();
        let b = a.clone();
        let mut c: bites::Bites = vec![9u8; 40][..].into();
        c.clone_from(&a);
        let mut d: bites::Bites = vec![9u8; 17][..].into();
        d.clone_from(&a);
        assert_eq!(&b[..], &a[..]);
        assert_eq!(&c[..], &a[..]);
        assert_eq!(&d[..], &a[..]);
        drop((a, b, c, d));
    }
}
