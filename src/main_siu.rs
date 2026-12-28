// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::game_kind::Words;
use wolges::{endgame_watch, error, game_args, siu_driver};

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;

#[derive(clap::Parser)]
#[command(
    about = "an engine that speaks SIU on its standard input and output",
    version = wolges::VERSION
)]
struct Cli {
    #[arg(
        long,
        value_name = "GB",
        default_value_t = endgame_watch::DEFAULT_MAX_MEMORY_GB,
        help = "keep the program within GB gigabytes (10^9 bytes each; 0: no limit)"
    )]
    max_memory: f64,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    Ok(siu_driver::run::<Words, false>(
        cli.game.make_game_config()?,
        endgame_watch::memory_limit(cli.max_memory)?,
    )?)
}
