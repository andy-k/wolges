// Copyright (C) 2020-2026 Andy Kurnia.

// the stable items, what a crate builds on to load a lexicon and generate a
// move: the version const; kwg's Kwg, its node readers, from_bytes_alloc, and
// kbwg_from_bytes_alloc; klv's Klv, from_bytes_alloc, and
// kbwg_from_bytes_alloc; and the alphabet, board_layout, game_config,
// game_state, bag, display, movegen, play_scorer, move_filter, move_picker,
// equity, win_pct, and error modules. Nothing else carries a promise. A stable
// name keeps its meaning; a change is additive (a new item, field, or json
// key); a new meaning takes a new name, and an old one goes only in a commit
// that says it removes it. The build identity is the version const, never a
// field in any file.

#[macro_use]
pub mod error;

pub mod alphabet;
pub mod alphagram;
pub mod anagrams;
pub mod auto;
pub mod bag;
pub mod bites;
pub mod bites_str;
pub mod board_layout;
pub mod build;
pub mod census;
pub mod cgp;
pub mod display;
pub mod endgame;
pub mod endgame_driver;
pub mod endgame_watch;
pub mod equity;
pub mod fash;
pub mod flags;
pub mod game_args;
pub mod game_config;
pub mod game_kind;
pub mod game_state;
pub mod game_timers;
pub mod glance;
pub mod hooks;
pub mod infer;
pub mod infer_fit;
pub mod inferred;
pub mod interned;
pub mod jumbled_woadwage;
pub mod kibitzer;
pub mod klv;
pub mod kwg;
pub mod leave;
pub mod leave_shared;
pub mod lexport;
#[cfg(test)]
mod library_toys;
pub mod matrix;
pub mod move_filter;
pub mod move_picker;
pub mod movegen;
pub mod notation;
pub mod opponent;
pub mod page;
pub mod parallelism;
pub mod play_scorer;
pub mod players;
#[cfg(not(target_family = "wasm"))]
pub mod preempty;
pub mod prob;
pub mod prune;
pub mod racks;
#[cfg(feature = "shell")]
mod rlhelper;
#[cfg(feature = "shell")]
pub mod shell_driver;
#[cfg(feature = "shell")]
mod shell_lines;
#[cfg(feature = "shell")]
pub mod shell_session;
pub mod sim;
pub mod simmer;
pub mod simmer_driver;
pub mod siu;
pub mod siu_driver;
pub mod stats;
pub mod streams;
pub mod text;
pub mod threats;
pub mod whole_file;
pub mod win_pct;
pub mod woadwage;
pub mod word_anagrams;
pub mod zone;

// the commit this was built from and the target, as build.rs stamps them
pub const VERSION: &str = env!("WOLGES_VERSION");

// what few calls need, kept apart for a page's first call
#[inline(always)]
pub(crate) fn apart<T>(mut run: impl FnMut() -> T) -> T {
    if cfg!(target_family = "wasm") {
        std::hint::black_box(&mut run as &mut dyn FnMut() -> T)()
    } else {
        run()
    }
}

// the bytes of the common cache line, x86's
pub(crate) const CACHE_LINE_BYTES: usize = 64;
