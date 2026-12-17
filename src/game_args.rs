// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{error, game_config};

// the game a binary plays: a bundled preset or a preset file, and what
// replaces each of its parts.
// flatten it last: its help heading carries over to the arguments after it.
#[derive(clap::Args, Clone)]
#[command(next_help_heading = "Game")]
pub struct GameArgs {
    #[arg(
        long,
        value_name = "NAME",
        help = "a bundled preset, by its name (english if no --preset-file)"
    )]
    pub(crate) preset: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "preset",
        help = "a preset file, instead of a bundled preset"
    )]
    pub(crate) preset_file: Option<std::path::PathBuf>,
    #[arg(
        long = game_config::TILES_KEY,
        value_name = "NAME",
        help = "bundled tiles, by their name, instead of the preset's"
    )]
    pub(crate) tiles: Option<String>,
    #[arg(
        long = game_config::TILES_FILE_KEY,
        value_name = "FILE",
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "tiles",
        help = "a tiles file, instead of the preset's tiles"
    )]
    pub(crate) tiles_file: Option<std::path::PathBuf>,
    #[arg(
        long = game_config::BOARD_KEY,
        value_name = "NAME",
        help = "a bundled board, by its name, instead of the preset's"
    )]
    pub(crate) board: Option<String>,
    #[arg(
        long = game_config::BOARD_FILE_KEY,
        value_name = "FILE",
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "board",
        help = "a board file, instead of the preset's board"
    )]
    pub(crate) board_file: Option<std::path::PathBuf>,
    #[command(flatten)]
    rules: RulesArgs,
}

// a flag for each rules key of a preset file, named as the key and taking the
// values it takes, made from game_config::RULES_KEYS so the two cannot drift.
// A key a file sets to yes or no is a switch instead, --key for yes and
// --no-key for no, the later of the two winning.
#[derive(Clone)]
pub struct RulesArgs {
    keys: Vec<(&'static str, String)>,
}

// the values a switch's key takes in a file
const YES_NO: &str = "yes|no";

// the id of a switch's no- flag
#[inline]
fn no_id(key: &str) -> String {
    format!("no-{key}")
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
            let value = if rules_key.values == YES_NO {
                if matches.get_flag(rules_key.key) {
                    Some("yes".to_string())
                } else if matches.get_flag(&no_id(rules_key.key)) {
                    Some("no".to_string())
                } else {
                    None
                }
            } else {
                matches.get_one::<String>(rules_key.key).cloned()
            };
            if let Some(value) = value {
                self.keys.retain(|&(key, _)| key != rules_key.key);
                self.keys.push((rules_key.key, value));
            }
        }
        Ok(())
    }
}

impl clap::Args for RulesArgs {
    #[inline]
    fn augment_args(command: clap::Command) -> clap::Command {
        command.args(game_config::RULES_KEYS.iter().flat_map(|rules_key| {
            let key = rules_key.key;
            if rules_key.values == YES_NO {
                vec![
                    clap::Arg::new(key)
                        .long(key)
                        .action(clap::ArgAction::SetTrue)
                        .overrides_with(no_id(key))
                        .help(format!("{}: yes, instead of the preset's", rules_key.about)),
                    clap::Arg::new(no_id(key))
                        .long(no_id(key))
                        .action(clap::ArgAction::SetTrue)
                        .overrides_with(key)
                        .help(format!("{}: no, instead of the preset's", rules_key.about)),
                ]
            } else {
                vec![
                    clap::Arg::new(key)
                        .long(key)
                        .value_name(rules_key.values)
                        .help(format!("{}, instead of the preset's", rules_key.about)),
                ]
            }
        }))
    }

    #[inline]
    fn augment_args_for_update(command: clap::Command) -> clap::Command {
        Self::augment_args(command)
    }
}

// a part given by its file, else by its name.
#[inline]
fn source<'a>(
    name: Option<&'a str>,
    file: Option<&'a std::path::Path>,
) -> Option<game_config::Source<'a>> {
    match file {
        Some(file) => Some(game_config::Source::File(file)),
        None => name.map(game_config::Source::Name),
    }
}

impl GameArgs {
    // a preset file and the files the options give are read from disk.
    #[inline]
    pub fn make_game_config(&self) -> error::Returns<game_config::GameConfig> {
        self.make_game_config_on(None)
    }

    // as make_game_config; with a game config given and no preset named (a
    // bundled one or a file), made of it instead of the preset (which is not
    // read), the options replacing only their parts
    #[inline]
    pub fn make_game_config_on(
        &self,
        given: Option<&game_config::GameConfig>,
    ) -> error::Returns<game_config::GameConfig> {
        let options = game_config::Options {
            preset: match (&self.preset_file, &self.preset) {
                (Some(file), _) => game_config::Source::File(file),
                (None, Some(name)) => game_config::Source::Name(name),
                (None, None) => game_config::Source::Name("english"),
            },
            tiles: source(self.tiles.as_deref(), self.tiles_file.as_deref()),
            board: source(self.board.as_deref(), self.board_file.as_deref()),
            keys: &self.rules.keys,
        };
        let read_file = |path: &std::path::Path| Ok(std::fs::read_to_string(path)?);
        let named = self.preset.is_some() || self.preset_file.is_some();
        match given.filter(|_| !named) {
            Some(given) => options.applied_to(given.clone(), &read_file),
            None => options.make_game_config(&read_file),
        }
    }
}
