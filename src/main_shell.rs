// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{endgame_watch, error, game_args, shell_driver, shell_session};

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;
#[cfg(test)]
mod shell_toys;

// --help says what the shell takes, --version which commit it was built from
#[derive(clap::Parser)]
#[command(
    about = "an interactive shell that keeps a game its commands build (help lists them)",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(long, help = "print no progress (until progress on)")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[arg(
        long,
        value_name = "GB",
        default_value_t = endgame_watch::DEFAULT_MAX_MEMORY_GB,
        help = "keep the program within GB gigabytes (10^9 bytes each; 0: no limit): an \
                endgame's table grows only while it fits"
    )]
    max_memory: f64,
    #[arg(long, allow_negative_numbers = true, help = wolges::parallelism::THREADS_HELP)]
    threads: Option<i64>,
    #[command(flatten)]
    game: game_args::GameArgs,
    #[arg(
        long,
        value_name = "standard|flipped",
        value_parser = ["standard", "flipped"],
        help = "how coordinates are shown and typed, instead of the preset's"
    )]
    coordinates: Option<String>,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let coordinates = match &cli.coordinates {
        Some(said) => (said == "flipped", true),
        None => (
            shell_session::preset_flipped_of(&cli.game)?.unwrap_or(false),
            false,
        ),
    };
    Ok(shell_driver::run_words_shell(shell_driver::ShellOptions {
        quiet: cli.quiet,
        memory: endgame_watch::memory_limit(cli.max_memory)?,
        threads: cli.threads,
        rules: cli.game.make_game_config()?,
        parts: shell_session::preset_parts_of(&cli.game)?,
        coordinates,
    })?)
}
