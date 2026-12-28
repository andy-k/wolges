// Copyright (C) 2020-2027 Andy Kurnia.

use wolges::endgame_watch;

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;

fn main() -> wolges::error::MainReturns {
    wolges::auto::main_of_words()
}
