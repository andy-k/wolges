// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::endgame_watch;

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;

fn main() -> wolges::error::MainReturns {
    wolges::auto::main::<wolges::game_kind::Words, false>()
}
