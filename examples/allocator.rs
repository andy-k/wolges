// Copyright (C) 2020-2026 Andy Kurnia.

#![cfg(test)]

// the tests that need the allocator to themselves: one #[global_allocator]
// for them all, each feature of it on the test's own thread (the tests run
// side by side): room past what the thread holds

use std::alloc::{GlobalAlloc, Layout, System};

thread_local! {
    static HELD: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    static ROOM: std::cell::Cell<Option<isize>> = const { std::cell::Cell::new(None) };
}

// whether growing by grow would pass this thread's room
fn refused(grow: usize) -> bool {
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

fn given(p: *mut u8, layout: Layout) {
    if !p.is_null() {
        held(layout.size() as isize);
    }
}

fn freed(layout: Layout) {
    held(-(layout.size() as isize));
}

struct Watching;

// safety: all allocations use System. The refusal and accounting only track
// sizes. A refused realloc leaves the original allocation in place.
// Refusing is answering null, which the contract allows; nothing here
// unwinds (the thread locals are reached by try_with).
unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        // safety: the caller supplies a valid, nonzero allocation layout.
        let p = unsafe { System.alloc(layout) };
        given(p, layout);
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        // safety: the caller supplies a valid, nonzero allocation layout.
        let p = unsafe { System.alloc_zeroed(layout) };
        given(p, layout);
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        freed(layout);
        // safety: the caller passes a live allocation from System and its layout.
        unsafe { System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if refused(new_size.saturating_sub(layout.size())) {
            return std::ptr::null_mut();
        }
        // safety: forward the live System allocation, layout, and valid size.
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            freed(layout);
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
