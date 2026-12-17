// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{error, game_config};

// the game a binary plays: a bundled preset or a preset file, and what
// replaces each of its parts.
// flatten it last: its help heading carries over to the arguments after it.
#[derive(clap::Args)]
#[command(next_help_heading = "Game")]
pub struct GameArgs {
    #[arg(
        long,
        value_name = "NAME",
        default_value = "english",
        help = "a bundled preset, by its name"
    )]
    preset: String,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "preset",
        help = "a preset file, instead of a bundled preset"
    )]
    preset_file: Option<String>,
    #[arg(
        long,
        value_name = "NAME",
        help = "bundled tiles, by their name, instead of the preset's"
    )]
    tiles: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "tiles",
        help = "a tiles file, instead of the preset's tiles"
    )]
    tiles_file: Option<String>,
    #[arg(
        long,
        value_name = "NAME",
        help = "a bundled board, by its name, instead of the preset's"
    )]
    board: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "board",
        help = "a board file, instead of the preset's board"
    )]
    board_file: Option<String>,
    #[arg(long, help = "the rack size, instead of the preset's")]
    rack_size: Option<u8>,
    #[arg(long, help = "jumbled rules; the word graph is then a .kad")]
    jumbled: bool,
    #[arg(
        long,
        help = "woadwage rules: a word, or two words of the lexicon joined; jumbled with --jumbled"
    )]
    woadwage: bool,
    #[arg(long, help = "the number of players, instead of the preset's")]
    players: Option<u8>,
    #[arg(
        long,
        value_name = "TILES:POINTS,...",
        help = "the bonus by tiles played (none for no bonus), instead of the preset's"
    )]
    bingo_bonus: Option<String>,
    #[arg(
        long,
        help = "the scoreless turns in a row that end a game (0: never), instead of the preset's"
    )]
    zeros_to_end: Option<u8>,
    #[arg(
        long,
        help = "the passes in a row that end a game (0: never), instead of the preset's"
    )]
    passes_to_end: Option<u8>,
    #[arg(
        long,
        help = "the fewest tiles the bag holds for an exchange, instead of the preset's"
    )]
    exchange_limit: Option<i16>,
    #[arg(
        long,
        value_name = "N|unlimited",
        help = "the exchanges each player may make, instead of the preset's"
    )]
    exchanges: Option<String>,
}

// a part given by its file, else by its name.
#[inline]
fn source<'a>(name: Option<&'a str>, file: Option<&'a str>) -> Option<game_config::Source<'a>> {
    match file {
        Some(file) => Some(game_config::Source::File(file)),
        None => name.map(game_config::Source::Name),
    }
}

impl GameArgs {
    // a preset file and the files the options give are read from disk.
    #[inline]
    pub fn make_game_config(&self) -> error::Returns<game_config::GameConfig> {
        game_config::Options {
            preset: match &self.preset_file {
                Some(file) => game_config::Source::File(file),
                None => game_config::Source::Name(&self.preset),
            },
            tiles: source(self.tiles.as_deref(), self.tiles_file.as_deref()),
            board: source(self.board.as_deref(), self.board_file.as_deref()),
            rack_size: self.rack_size,
            jumbled: self.jumbled,
            woadwage: self.woadwage,
            players: self.players,
            bingo_bonus: self.bingo_bonus.as_deref(),
            zeros_to_end: self.zeros_to_end,
            passes_to_end: self.passes_to_end,
            exchange_limit: self.exchange_limit,
            exchanges: self.exchanges.as_deref(),
        }
        .make_game_config(&|path| Ok(std::fs::read_to_string(path)?))
    }
}
