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
    #[command(flatten)]
    rules: RulesArgs,
}

// a flag for each rules key of a preset file, named as the key and taking the
// values it takes, made from game_config::RULES_KEYS so the two cannot drift.
pub struct RulesArgs {
    keys: Vec<(&'static str, String)>,
}

impl clap::FromArgMatches for RulesArgs {
    #[inline]
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut rules = Self { keys: Vec::new() };
        rules.update_from_arg_matches(matches)?;
        Ok(rules)
    }

    #[inline]
    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        for rules_key in game_config::RULES_KEYS {
            if let Some(value) = matches.get_one::<String>(rules_key.key) {
                self.keys.retain(|&(key, _)| key != rules_key.key);
                self.keys.push((rules_key.key, value.clone()));
            }
        }
        Ok(())
    }
}

impl clap::Args for RulesArgs {
    #[inline]
    fn augment_args(command: clap::Command) -> clap::Command {
        command.args(game_config::RULES_KEYS.iter().map(|rules_key| {
            clap::Arg::new(rules_key.key)
                .long(rules_key.key)
                .value_name(rules_key.values)
                .help(format!("{}, instead of the preset's", rules_key.about))
        }))
    }

    #[inline]
    fn augment_args_for_update(command: clap::Command) -> clap::Command {
        Self::augment_args(command)
    }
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
            keys: &self.rules.keys,
        }
        .make_game_config(&|path| Ok(std::fs::read_to_string(path)?))
    }
}
