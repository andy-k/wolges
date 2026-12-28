// Copyright (C) 2020-2027 Andy Kurnia.

use super::{alphabet, board_layout, census, equity, error, klv, kwg, play_scorer, racks, text};
use std::str::FromStr;

#[derive(Clone)]
pub enum GameRules {
    Classic,
    Jumbled,
    Woadwage, // a word, or two words of the lexicon joined (woadwage.rs)
    // never given where one-word rules keep woadwage out
    JumbledWoadwage, // a jumbled word, or two jumbled words joined
}

#[derive(Clone)]
pub struct StaticGameConfig {
    pub game_rules: GameRules,
    pub alphabet: alphabet::Alphabet,
    pub board_layout: board_layout::BoardLayout,
    pub rack_size: u8,
    pub num_played_bonus: [i16; 256],
    pub num_players: u8,
    pub num_passes_to_end: u8,
    pub challenges_are_passes: bool, // count challenge as pass turn or as zero turn
    pub num_zeros_to_end: u8,
    pub zeros_can_end_empty_board: bool,
    pub exchanges_are_zeros: bool,
    pub exchanges_allowed_per_player: i16,
    pub exchange_tile_limit: i16, // >= 1
    pub going_out_doubles: bool,  // else plus/minus
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Generation,
    Inference,
    Tables,
    Sim,
    Endgame,
}

pub const OPS: [Op; 5] = [
    Op::Generation,
    Op::Inference,
    Op::Tables,
    Op::Sim,
    Op::Endgame,
];

#[derive(Clone)]
pub enum GameConfig {
    Static(StaticGameConfig),
}

impl GameConfig {
    #[inline(always)]
    pub fn alphabet(&self) -> &alphabet::Alphabet {
        match self {
            GameConfig::Static(x) => &x.alphabet,
        }
    }

    #[inline(always)]
    pub fn board_layout(&self) -> &board_layout::BoardLayout {
        match self {
            GameConfig::Static(x) => &x.board_layout,
        }
    }

    #[inline(always)]
    pub fn rack_size(&self) -> u8 {
        match self {
            GameConfig::Static(x) => x.rack_size,
        }
    }

    #[inline(always)]
    pub fn num_players(&self) -> u8 {
        match self {
            GameConfig::Static(x) => x.num_players,
        }
    }

    #[inline(always)]
    pub fn num_passes_to_end(&self) -> u8 {
        match self {
            GameConfig::Static(x) => x.num_passes_to_end,
        }
    }

    #[inline(always)]
    pub fn challenges_are_passes(&self) -> bool {
        match self {
            GameConfig::Static(x) => x.challenges_are_passes,
        }
    }

    #[inline(always)]
    pub fn num_zeros_to_end(&self) -> u8 {
        match self {
            GameConfig::Static(x) => x.num_zeros_to_end,
        }
    }

    #[inline(always)]
    pub fn zeros_can_end_empty_board(&self) -> bool {
        match self {
            GameConfig::Static(x) => x.zeros_can_end_empty_board,
        }
    }

    #[inline(always)]
    pub fn exchanges_are_zeros(&self) -> bool {
        match self {
            GameConfig::Static(x) => x.exchanges_are_zeros,
        }
    }

    #[inline(always)]
    pub fn exchanges_allowed_per_player(&self) -> i16 {
        match self {
            GameConfig::Static(x) => x.exchanges_allowed_per_player,
        }
    }

    #[inline(always)]
    pub fn exchange_tile_limit(&self) -> i16 {
        match self {
            GameConfig::Static(x) => x.exchange_tile_limit,
        }
    }

    // whether the rules allow an exchange with this many tiles in the bag: at
    // least the exchange tile limit (a count past i64 is past any limit)
    #[inline(always)]
    pub fn bag_allows_exchange(&self, bag_len: impl TryInto<i64>) -> bool {
        (bag_len.try_into().ok())
            .is_none_or(|bag_len: i64| bag_len >= i64::from(self.exchange_tile_limit()))
    }

    #[inline(always)]
    pub fn going_out_doubles(&self) -> bool {
        match self {
            GameConfig::Static(x) => x.going_out_doubles,
        }
    }

    #[inline(always)]
    pub fn num_played_bonus(&self, num_played: u8) -> i16 {
        match self {
            GameConfig::Static(x) => x.num_played_bonus[num_played as usize],
        }
    }

    // never positive
    #[inline(always)]
    pub fn time_adjustment(&self, clock_ms: i64) -> i64 {
        match self {
            GameConfig::Static(..) => {
                // branchless
                -(((!clock_ms / 60000) + 1) * 10) & -i64::from(clock_ms < 0)
            }
        }
    }

    #[inline(always)]
    pub fn game_rules(&self) -> &GameRules {
        match self {
            GameConfig::Static(x) => &x.game_rules,
        }
    }

    // the same game under the jumbled rules; it copies the alphabet and board
    // rather than building them again
    #[inline]
    pub fn jumbled(&self) -> Self {
        match self {
            GameConfig::Static(x) => GameConfig::Static(StaticGameConfig {
                game_rules: GameRules::Jumbled,
                ..x.clone()
            }),
        }
    }

    #[inline]
    pub fn woadwage(&self) -> Self {
        match self {
            GameConfig::Static(x) => GameConfig::Static(StaticGameConfig {
                game_rules: GameRules::Woadwage,
                ..x.clone()
            }),
        }
    }

    #[inline]
    pub fn jumbled_woadwage(&self) -> Self {
        match self {
            GameConfig::Static(x) => GameConfig::Static(StaticGameConfig {
                game_rules: GameRules::JumbledWoadwage,
                ..x.clone()
            }),
        }
    }
}

// the bonus by tiles played: each of bonuses, in ascending order of tiles, for
// its tiles and up until the next one's
#[inline]
pub fn make_num_played_bonus(bonuses: &[(u8, i16)]) -> [i16; 256] {
    let mut num_played_bonus = [0; 256];
    for &(num_played, bonus) in bonuses {
        num_played_bonus[usize::from(num_played)..].fill(bonus);
    }
    num_played_bonus
}

#[inline]
pub fn make_catalan_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_catalan_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_catalan_game_config() -> GameConfig {
    make_catalan_game_config().jumbled()
}

#[inline]
pub fn make_super_catalan_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_super_catalan_alphabet(),
        board_layout: board_layout::make_super_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_super_catalan_game_config() -> GameConfig {
    make_super_catalan_game_config().jumbled()
}

#[inline]
pub fn make_dutch_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_dutch_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_dutch_game_config() -> GameConfig {
    make_dutch_game_config().jumbled()
}

#[inline]
pub fn make_english_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_english_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: true,
    })
}

#[cfg(test)]
#[inline]
pub fn make_exchange_test_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_english_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 2,
        challenges_are_passes: true,
        num_zeros_to_end: 3,
        zeros_can_end_empty_board: false,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 1,
        going_out_doubles: true,
    })
}

#[cfg(test)]
#[inline]
pub fn make_exchange_unsolvable_test_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_english_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 2,
        challenges_are_passes: true,
        num_zeros_to_end: 3,
        zeros_can_end_empty_board: false,
        exchanges_are_zeros: false,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 1,
        going_out_doubles: true,
    })
}

#[cfg(test)]
#[inline]
pub fn make_board_test_game_config(board_layout: board_layout::BoardLayout) -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_english_alphabet(),
        board_layout,
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: true,
    })
}

#[inline]
pub fn make_jumbled_english_game_config() -> GameConfig {
    make_english_game_config().jumbled()
}

#[inline]
pub fn make_woadwage_english_game_config() -> GameConfig {
    make_english_game_config().woadwage()
}

#[inline]
pub fn make_jumbled_woadwage_english_game_config() -> GameConfig {
    make_english_game_config().jumbled_woadwage()
}

#[cfg(test)]
#[inline]
pub fn make_jumbled_hex_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Jumbled,
        alphabet: alphabet::make_hex_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: true,
    })
}

#[inline]
pub fn make_punctured_english_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_english_alphabet(),
        board_layout: board_layout::make_punctured_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: true,
    })
}

#[inline]
pub fn make_hong_kong_english_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_hong_kong_english_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 9,
        num_played_bonus: make_num_played_bonus(&[(9, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 9,
        going_out_doubles: true,
    })
}

#[inline]
pub fn make_super_english_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_super_english_alphabet(),
        board_layout: board_layout::make_super_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: true,
    })
}

#[inline]
pub fn make_jumbled_super_english_game_config() -> GameConfig {
    make_super_english_game_config().jumbled()
}

#[inline]
pub fn make_french_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_french_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_french_game_config() -> GameConfig {
    make_french_game_config().jumbled()
}

#[inline]
pub fn make_german_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_german_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 4,
        challenges_are_passes: false,
        num_zeros_to_end: 0,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_german_game_config() -> GameConfig {
    make_german_game_config().jumbled()
}

#[inline]
pub fn make_super_german_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_super_german_alphabet(),
        board_layout: board_layout::make_super_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 4,
        challenges_are_passes: false,
        num_zeros_to_end: 0,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_super_german_game_config() -> GameConfig {
    make_super_german_game_config().jumbled()
}

// the Italian set on the standard board, played as the English game is but as
// the Italian federation's Regolamento di gioco (2024) has it for going out,
// plus/minus (art. 40: each subtracts its own rack, and whoever goes out adds
// the other's), and for exchanging, with at least three tiles in the bag (art.
// 34)
#[inline]
pub fn make_italian_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_italian_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 3,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_italian_game_config() -> GameConfig {
    make_italian_game_config().jumbled()
}

#[inline]
pub fn make_norwegian_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_norwegian_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_norwegian_game_config() -> GameConfig {
    make_norwegian_game_config().jumbled()
}

// http://www.pfs.org.pl/regulaminy.php
// select the second tab.
#[inline]
pub fn make_polish_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_polish_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 4,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: false,
        exchanges_allowed_per_player: 3,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_polish_game_config() -> GameConfig {
    make_polish_game_config().jumbled()
}

#[inline]
pub fn make_slovene_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_slovene_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_slovene_game_config() -> GameConfig {
    make_slovene_game_config().jumbled()
}

// https://fisescrabble.org/reglamentos/modalidad-clasica/
#[inline]
pub fn make_spanish_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_spanish_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 4,
        challenges_are_passes: true,
        num_zeros_to_end: 12,
        zeros_can_end_empty_board: false,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 1,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_spanish_game_config() -> GameConfig {
    make_spanish_game_config().jumbled()
}

#[inline]
pub fn make_swedish_game_config() -> GameConfig {
    GameConfig::Static(StaticGameConfig {
        game_rules: GameRules::Classic,
        alphabet: alphabet::make_swedish_alphabet(),
        board_layout: board_layout::make_standard_board_layout(),
        rack_size: 7,
        num_played_bonus: make_num_played_bonus(&[(7, 50)]),
        num_players: 2,
        num_passes_to_end: 0,
        challenges_are_passes: false,
        num_zeros_to_end: 6,
        zeros_can_end_empty_board: true,
        exchanges_are_zeros: true,
        exchanges_allowed_per_player: i16::MAX,
        exchange_tile_limit: 7,
        going_out_doubles: false,
    })
}

#[inline]
pub fn make_jumbled_swedish_game_config() -> GameConfig {
    make_swedish_game_config().jumbled()
}

pub type MakeGameConfig = fn() -> GameConfig;

pub const GAME_CONFIGS: &[(&str, MakeGameConfig)] = &[
    ("catalan", make_catalan_game_config),
    ("dutch", make_dutch_game_config),
    ("english", make_english_game_config),
    ("french", make_french_game_config),
    ("german", make_german_game_config),
    ("hong-kong-english", make_hong_kong_english_game_config),
    ("italian", make_italian_game_config),
    (
        "jumbled-woadwage-english",
        make_jumbled_woadwage_english_game_config,
    ),
    ("norwegian", make_norwegian_game_config),
    ("polish", make_polish_game_config),
    ("slovene", make_slovene_game_config),
    ("spanish", make_spanish_game_config),
    ("super-catalan", make_super_catalan_game_config),
    ("super-english", make_super_english_game_config),
    ("super-german", make_super_german_game_config),
    ("swedish", make_swedish_game_config),
    ("woadwage-english", make_woadwage_english_game_config),
];

#[inline]
pub fn make_game_config_by_name(name: &str) -> Option<GameConfig> {
    GAME_CONFIGS
        .iter()
        .find(|(this_name, _)| *this_name == name)
        .map(|(_, make)| make())
}

// a number from a game's text, or an error saying what it was read for.
#[inline]
fn number<T: FromStr>(what: &str, value: &str) -> error::Returns<T>
where
    T::Err: std::fmt::Display,
{
    T::from_str(value).map_err(|e| {
        error::new(format!(
            "{what} {value}: {e}",
            value = error::Quoted(&value)
        ))
        .into()
    })
}

// a bonus table's text: none, or TILES:POINTS entries split by commas, in
// ascending order of tiles, each for its tiles and up until the next entry's,
// such as 7:50, or 7:30,8:40,9:50, or 7:50,8:0 for exactly 7; read in one pass
// into the table, each entry filling it from its tiles on
#[inline]
pub fn parse_num_played_bonus(s: &str) -> error::Returns<[i16; 256]> {
    let mut num_played_bonus = [0; 256];
    if s == "none" {
        return Ok(num_played_bonus);
    }
    let mut last = 0;
    for entry in s.split(',') {
        let Some((num_played, bonus)) = entry.split_once(':') else {
            return_error!(format!(
                "a bonus is tiles:points, as in 7:50, not {entry}",
                entry = error::Quoted(&entry)
            ));
        };
        let num_played = number::<u8>("a bonus's tiles", num_played)?;
        if num_played == 0 {
            return_error!("a bonus is for 1 tile or more, not 0".into());
        }
        if num_played <= last {
            return_error!(format!(
                "the bonuses are in ascending order of tiles, not {num_played} after {last}"
            ));
        }
        last = num_played;
        // from these tiles on; a bonus for more tiles than a rack holds is
        // taken, and never paid
        num_played_bonus[usize::from(num_played)..].fill(number("a bonus's points", bonus)?);
    }
    Ok(num_played_bonus)
}

// a part of a game a preset file gives by one of its two keys, bundled by its
// name or a file, never both.
#[inline]
fn take_part<'a>(
    values: &mut std::collections::BTreeMap<&str, &'a str>,
    name_key: &str,
    file_key: &str,
) -> error::Returns<Source<'a>> {
    match (values.remove(name_key), values.remove(file_key)) {
        (Some(name), None) => Ok(Source::Name(name)),
        (None, Some(file)) => Ok(Source::File(std::path::Path::new(file))),
        (Some(_), Some(_)) => return_error!(format!("{name_key} and {file_key} are both given")),
        (None, None) => return_error!(format!("{name_key} or {file_key} is missing")),
    }
}

#[inline]
fn yes_no(value: &str) -> error::Returns<bool> {
    match value {
        "yes" => Ok(true),
        "no" => Ok(false),
        _ => Err(error::new(format!(
            "{value} is not yes or no",
            value = error::Quoted(&value)
        ))
        .into()),
    }
}

#[inline]
fn parse_exchanges(value: &str) -> error::Returns<i16> {
    match value {
        "unlimited" => Ok(i16::MAX),
        exchanges => number("the exchanges", exchanges),
    }
}

// a game as the text of a preset file (new_static_from_text reads it back as
// the same game), written to out: its tiles and its board from these sources,
// by name or by file (a file's path as it is given), then each key of
// RULES_KEYS, in its order, with the game's value
#[inline]
pub fn write_preset_text(
    (tiles, board): (Source<'_>, Source<'_>),
    flipped: bool,
    gc: &GameConfig,
    out: &mut impl std::fmt::Write,
) -> std::fmt::Result {
    for (source, name_key, file_key) in [
        (tiles, TILES_KEY, TILES_FILE_KEY),
        (board, BOARD_KEY, BOARD_FILE_KEY),
    ] {
        match source {
            Source::Name(name) => writeln!(out, "{name_key} {name}")?,
            Source::File(file) => writeln!(out, "{file_key} {}", error::ShellWord(file))?,
        }
    }
    let coordinates = if flipped { "flipped" } else { "standard" };
    writeln!(out, "{COORDINATES_KEY} {coordinates}")?;
    for rules_key in RULES_KEYS {
        write!(out, "{} ", rules_key.key)?;
        (rules_key.write)(gc, out)?;
        writeln!(out)?;
    }
    Ok(())
}

// whether a preset file's text has its coordinates flipped, if it says
#[inline]
pub fn preset_file_flipped(text: &str) -> error::Returns<Option<bool>> {
    for line in text::lines(text) {
        if let Some((COORDINATES_KEY, value)) = line.trim_end().split_once(' ') {
            return Ok(Some(flipped_value(value.trim_start())?));
        }
    }
    Ok(None)
}

#[inline]
fn flipped_value(value: &str) -> error::Returns<bool> {
    match value {
        "standard" => Ok(false),
        "flipped" => Ok(true),
        value => return_error!(format!(
            "{value} is not standard or flipped",
            value = error::Quoted(&value)
        )),
    }
}

// the tiles and the board a bundled preset is made of, by their names: the
// tiles named as the preset, less a woadwage or jumbled woadwage prefix, on
// the super board for a super preset and the standard one for the rest
#[inline]
pub fn bundled_parts(preset: &str) -> (&str, &'static str) {
    let tiles = (preset.strip_prefix("jumbled-woadwage-"))
        .or_else(|| preset.strip_prefix("woadwage-"))
        .unwrap_or(preset);
    let board = if preset.starts_with("super-") {
        "super"
    } else {
        "standard"
    };
    (tiles, board)
}

// a part of a game as an option or a preset file gives it, kept past the line
// that read it: bundled by its name, or a file (its path as read, a preset
// file's made next to it)
#[derive(Clone)]
pub enum PartSource {
    Name(String),
    File(std::path::PathBuf),
}

impl PartSource {
    #[inline]
    pub fn source(&self) -> Source<'_> {
        match self {
            Self::Name(name) => Source::Name(name),
            Self::File(file) => Source::File(file),
        }
    }
}

// the tiles and the board of a preset file's text, as it names them, a file
// next to the preset file
#[inline]
pub fn preset_file_parts(
    file: &std::path::Path,
    text: &str,
) -> error::Returns<(PartSource, PartSource)> {
    let (mut tiles, mut board) = (None, None);
    for line in text::lines(text) {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.trim_end().split_once(' ') else {
            return_error!(format!(
                "{line} is not a key and a value",
                line = error::Quoted(&line)
            ));
        };
        let value = preset_value(value.trim_start());
        let part = match key {
            TILES_KEY | TILES_FILE_KEY => &mut tiles,
            BOARD_KEY | BOARD_FILE_KEY => &mut board,
            _ => continue,
        };
        *part = Some(match key {
            TILES_FILE_KEY | BOARD_FILE_KEY => {
                PartSource::File(next_to(file, std::path::Path::new(value.as_ref())))
            }
            _ => PartSource::Name(value.into_owned()),
        });
    }
    match (tiles, board) {
        (Some(tiles), Some(board)) => Ok((tiles, board)),
        _ => return_error!(format!(
            "{}: its tiles or its board is missing",
            error::ShellWord(file)
        )),
    }
}

// a value as a preset file holds it: one word as the shell's line splitting
// reads it where it holds a quote or a backslash (as write_preset_text writes
// a file's name), else as written
#[inline]
fn preset_value(value: &str) -> std::borrow::Cow<'_, str> {
    if value.contains(['\'', '"', '\\'])
        && let Ok(mut words) = shell_words::split(value)
        && let [word] = &mut words[..]
    {
        return std::mem::take(word).into();
    }
    value.into()
}

// a path in a preset file is relative to the preset file.
#[inline]
fn next_to(file: &std::path::Path, path: &std::path::Path) -> std::path::PathBuf {
    match file.parent() {
        Some(dir) => dir.join(path),
        None => path.into(),
    }
}

// a part of a game given by an option: bundled by its name, or a file; a name
// is never read as a file, nor a file taken as a name.
#[derive(Clone)]
pub enum Source<'a> {
    Name(&'a str),
    File(&'a std::path::Path),
}

impl Source<'_> {
    #[inline]
    fn make_alphabet(
        self,
        read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
    ) -> error::Returns<alphabet::Alphabet> {
        match self {
            Self::Name(name) => alphabet::make_alphabet_named(name),
            Self::File(file) => alphabet::make_alphabet_from_file(file, read_file),
        }
    }

    #[inline]
    fn make_board_layout(
        self,
        read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
    ) -> error::Returns<board_layout::BoardLayout> {
        match self {
            Self::Name(name) => board_layout::make_board_layout_named(name),
            Self::File(file) => board_layout::make_board_layout_from_file(file, read_file),
        }
    }
}

// the keys of a preset file that give its tiles and its board, bundled by
// their name or a file, and the flags of the same names that replace them.
pub const TILES_KEY: &str = "tiles";
pub const TILES_FILE_KEY: &str = "tiles-file";
pub const BOARD_KEY: &str = "board";
pub const BOARD_FILE_KEY: &str = "board-file";

// the key of how a preset shows coordinates, standard where it does not say
pub const COORDINATES_KEY: &str = "coordinates";

// a rules key of a game: a line of a preset file, and the flag of the same
// name that replaces the preset's value, taking the values the file takes. The
// file reader and the flags are both made from this one list, in its order (a
// bonus is read for the rack size before it).
pub struct RulesKey {
    pub key: &'static str,
    pub values: &'static str,
    pub about: &'static str,
    set: fn(&mut StaticGameConfig, &str) -> error::Returns<()>,
    write: fn(&GameConfig, &mut dyn std::fmt::Write) -> std::fmt::Result,
}

// a switch's value as a preset file gives it
#[inline]
fn yes_no_text(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

pub const RULES_KEYS: &[RulesKey] = &[
    RulesKey {
        key: "rules",
        values: "classic|jumbled|woadwage|jumbled-woadwage",
        about: "the rules (jumbled: a word's letters in any order, its word graph a .kad; woadwage: a word, or two words of the lexicon joined)",
        set: |config, value| {
            config.game_rules = match value {
                "classic" => GameRules::Classic,
                "jumbled" => GameRules::Jumbled,
                "woadwage" => GameRules::Woadwage,
                "jumbled-woadwage" => GameRules::JumbledWoadwage,
                rules => return_error!(format!(
                    "{rules} is not classic, jumbled, woadwage, or jumbled-woadwage",
                    rules = error::Quoted(&rules)
                )),
            };
            Ok(())
        },
        write: |gc, out| {
            out.write_str(match gc.game_rules() {
                GameRules::Classic => "classic",
                GameRules::Jumbled => "jumbled",
                GameRules::Woadwage => "woadwage",
                GameRules::JumbledWoadwage => "jumbled-woadwage",
            })
        },
    },
    RulesKey {
        key: "rack-size",
        values: "N",
        about: "the rack size",
        set: |config, value| {
            config.rack_size = number("rack-size", value)?;
            Ok(())
        },
        write: |gc, out| write!(out, "{}", gc.rack_size()),
    },
    RulesKey {
        key: "players",
        values: "N",
        about: "the number of players",
        set: |config, value| {
            config.num_players = number("players", value)?;
            Ok(())
        },
        write: |gc, out| write!(out, "{}", gc.num_players()),
    },
    RulesKey {
        key: "played-bonus",
        values: "TILES:POINTS,...",
        about: "the bonus by tiles played, for any count: TILES:POINTS for TILES tiles and up \
                until the next entry, in ascending order of tiles, the points negative for a \
                penalty, as in 7:50 or 4:10,6:-10 (none for no bonus)",
        set: |config, value| {
            config.num_played_bonus = parse_num_played_bonus(value)?;
            Ok(())
        },
        write: |gc, out| {
            // an entry at each count whose bonus differs from the count's
            // before, none for no bonus
            let bonus = |n| gc.num_played_bonus(n);
            let mut entries = (1..=u8::MAX).filter(|&n| bonus(n) != bonus(n - 1));
            let Some(first) = entries.next() else {
                return out.write_str("none");
            };
            write!(out, "{first}:{}", bonus(first))?;
            for n in entries {
                write!(out, ",{n}:{}", bonus(n))?;
            }
            Ok(())
        },
    },
    RulesKey {
        key: "zeros-to-end",
        values: "N",
        about: "the scoreless turns in a row that end a game (0: never)",
        set: |config, value| {
            config.num_zeros_to_end = number("zeros-to-end", value)?;
            Ok(())
        },
        write: |gc, out| write!(out, "{}", gc.num_zeros_to_end()),
    },
    RulesKey {
        key: "passes-to-end",
        values: "N",
        about: "the passes in a row that end a game (0: never)",
        set: |config, value| {
            config.num_passes_to_end = number("passes-to-end", value)?;
            Ok(())
        },
        write: |gc, out| write!(out, "{}", gc.num_passes_to_end()),
    },
    RulesKey {
        key: "zeros-can-end-empty-board",
        values: "yes|no",
        about: "whether the scoreless turns end a game on an empty board",
        set: |config, value| {
            config.zeros_can_end_empty_board = yes_no(value)?;
            Ok(())
        },
        write: |gc, out| out.write_str(yes_no_text(gc.zeros_can_end_empty_board())),
    },
    RulesKey {
        key: "challenges-are-passes",
        values: "yes|no",
        about: "whether a play withdrawn is a pass (no: a scoreless turn)",
        set: |config, value| {
            config.challenges_are_passes = yes_no(value)?;
            Ok(())
        },
        write: |gc, out| out.write_str(yes_no_text(gc.challenges_are_passes())),
    },
    RulesKey {
        key: "exchanges-are-zeros",
        values: "yes|no",
        about: "whether an exchange is a scoreless turn",
        set: |config, value| {
            config.exchanges_are_zeros = yes_no(value)?;
            Ok(())
        },
        write: |gc, out| out.write_str(yes_no_text(gc.exchanges_are_zeros())),
    },
    RulesKey {
        key: "exchanges",
        values: "N|unlimited",
        about: "the exchanges each player may make",
        set: |config, value| {
            config.exchanges_allowed_per_player = parse_exchanges(value)?;
            Ok(())
        },
        write: |gc, out| match gc.exchanges_allowed_per_player() {
            i16::MAX => out.write_str("unlimited"),
            exchanges => write!(out, "{exchanges}"),
        },
    },
    RulesKey {
        key: "exchange-limit",
        values: "N",
        about: "the fewest tiles the bag holds for an exchange",
        set: |config, value| {
            config.exchange_tile_limit = number("exchange-limit", value)?;
            Ok(())
        },
        write: |gc, out| write!(out, "{}", gc.exchange_tile_limit()),
    },
    RulesKey {
        key: "going-out-doubles",
        values: "yes|no",
        about: "whether going out scores the tiles left doubled (no: plus/minus)",
        set: |config, value| {
            config.going_out_doubles = yes_no(value)?;
            Ok(())
        },
        write: |gc, out| out.write_str(yes_no_text(gc.going_out_doubles())),
    },
];

// the game a set of options makes: a preset (bundled or a file), and what
// replaces each of its parts.
pub struct Options<'a, V: AsRef<str> = &'a str> {
    pub preset: Source<'a>,
    pub tiles: Option<Source<'a>>,
    pub board: Option<Source<'a>>,
    pub keys: &'a [(&'a str, V)], // rules keys and values, as in a file
}

impl<V: AsRef<str>> Options<'_, V> {
    #[inline]
    pub fn make_game_config(
        &self,
        read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
    ) -> error::Returns<GameConfig> {
        let preset = match self.preset {
            Source::Name(name) => make_game_config_by_name(name).ok_or_else(|| {
                error::new(format!(
                    "{name} is not a bundled preset ({})",
                    GAME_CONFIGS
                        .iter()
                        .map(|&(name, _)| name)
                        .collect::<Vec<_>>()
                        .join(", "),
                    name = error::Quoted(&name)
                ))
            })?,
            Source::File(file) => {
                let text = read_file(file).map_err(|e| {
                    error::new(format!(
                        "{} is not a readable file: {e}",
                        error::ShellWord(file)
                    ))
                })?;
                GameConfig::new_static_from_text(&text, &|path| read_file(&next_to(file, path)))
                    .map_err(|e| error::new(format!("{}: {e}", error::ShellWord(file))))?
            }
        };
        self.applied_to(preset, read_file)
    }

    // given, with what these options replace of it replaced (their preset not
    // read)
    #[inline]
    pub fn applied_to(
        &self,
        given: GameConfig,
        read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
    ) -> error::Returns<GameConfig> {
        let GameConfig::Static(mut config) = given;
        if let Some(tiles) = self.tiles.clone() {
            config.alphabet = tiles.make_alphabet(read_file)?;
        }
        if let Some(board) = self.board.clone() {
            config.board_layout = board.make_board_layout(read_file)?;
        }
        if let Some((key, _)) =
            (self.keys.iter()).find(|(key, _)| RULES_KEYS.iter().all(|r| r.key != *key))
        {
            return_error!(format!("{key} is not a preset key"));
        }
        for rules_key in RULES_KEYS {
            for (_, value) in self.keys.iter().filter(|(key, _)| *key == rules_key.key) {
                let value = value.as_ref();
                (rules_key.set)(&mut config, value)?;
            }
        }
        let game_config = GameConfig::Static(config);
        game_config.check_parts()?;
        game_config.check_scores()?;
        Ok(game_config)
    }
}

impl GameConfig {
    // a game as text: one "key value" a line, each of these keys once -- tiles
    // (bundled tiles by their name) or tiles-file (a file like
    // src/alphabets/*), board (a bundled board layout by its name) or
    // board-file (a board file), and each key of RULES_KEYS with one of its
    // values, such as rules classic, rack-size 7, or played-bonus 7:50, none
    // left out. A name is never read as a file, nor a file taken as a name. A
    // line starting with # is a comment and a blank line is ignored. A file is
    // what read_file returns for its path.
    #[inline]
    pub fn new_static_from_text(
        s: &str,
        read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
    ) -> error::Returns<Self> {
        let (mut keys, mut read) = (std::collections::BTreeSet::new(), Vec::new());
        for line in text::lines(s) {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.trim_end().split_once(' ') else {
                return_error!(format!(
                    "{line} is not a key and a value",
                    line = error::Quoted(&line)
                ));
            };
            if !keys.insert(key) {
                return_error!(format!("{key} is given twice"));
            }
            read.push((key, preset_value(value.trim_start())));
        }
        let mut values = (read.iter())
            .map(|(key, value)| (*key, value.as_ref()))
            .collect::<std::collections::BTreeMap<_, _>>();
        // the rules fields start at nothing, each set from its key below
        let mut config = StaticGameConfig {
            alphabet: take_part(&mut values, TILES_KEY, TILES_FILE_KEY)?
                .make_alphabet(read_file)?,
            board_layout: take_part(&mut values, BOARD_KEY, BOARD_FILE_KEY)?
                .make_board_layout(read_file)?,
            game_rules: GameRules::Classic,
            rack_size: 0,
            num_played_bonus: [0; 256],
            num_players: 0,
            num_passes_to_end: 0,
            challenges_are_passes: false,
            num_zeros_to_end: 0,
            zeros_can_end_empty_board: false,
            exchanges_are_zeros: false,
            exchanges_allowed_per_player: 0,
            exchange_tile_limit: 0,
            going_out_doubles: false,
        };
        if let Some(value) = values.remove(COORDINATES_KEY) {
            flipped_value(value)?;
        }
        for rules_key in RULES_KEYS {
            let Some(value) = values.remove(rules_key.key) else {
                return_error!(format!("{} is missing", rules_key.key));
            };
            (rules_key.set)(&mut config, value)?;
        }
        if let Some(key) = values.keys().next() {
            return_error!(format!("{key} is not a preset key"));
        }
        let game_config = Self::Static(config);
        game_config.check_parts()?;
        game_config.check_scores()?;
        Ok(game_config)
    }

    #[inline]
    pub fn supports(&self, op: Op) -> error::Returns<()> {
        match op {
            Op::Generation | Op::Sim | Op::Endgame => Ok(()),
            Op::Inference => census::check_letters(self.alphabet().len() as usize),
            Op::Tables => {
                if self.rack_size() > racks::MAX_RACK_SIZE {
                    return_error!(format!(
                        "a rack table holds racks of at most {} {}",
                        racks::MAX_RACK_SIZE,
                        crate::text::plural(&racks::MAX_RACK_SIZE, "tile", "tiles")
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn check_parts(&self) -> error::Returns<()> {
        if self.rack_size() == 0
            || self.num_players() == 0
            || self.exchanges_allowed_per_player() < 0
            || self.exchange_tile_limit() < 1
        {
            return_error!("a game has a rack, a player and an exchange limit of 1 or more".into());
        }
        Ok(())
    }

    #[inline]
    pub fn most_one_play_can_score(&self) -> u128 {
        let board_layout = self.board_layout();
        let dim = board_layout.dim();
        let premiums = board_layout.premiums();
        let alphabet = self.alphabet();
        let rack_size = u128::from(self.rack_size());
        let tile_score = (0..alphabet.len())
            .map(|tile| u128::from(alphabet.score(tile).unsigned_abs()))
            .max()
            .unwrap_or(0);
        let tile_multiplier = premiums
            .iter()
            .map(|premium| premium.tile_multiplier.max(1) as u128)
            .max()
            .unwrap_or(1);
        let word_multiplier = premiums
            .iter()
            .map(|premium| premium.word_multiplier.max(1) as u128)
            .max()
            .unwrap_or(1);
        let mut lane_word_multiplier = 1u128;
        for down in [false, true] {
            let (lanes, len) = if down {
                (dim.cols, dim.rows)
            } else {
                (dim.rows, dim.cols)
            };
            for lane in 0..lanes {
                let multiplier = |i| {
                    let idx = if down {
                        dim.at_on_board(i, lane)
                    } else {
                        dim.at_on_board(lane, i)
                    };
                    premiums[idx].word_multiplier.max(1) as u128
                };
                let mut product = 1u128;
                let mut left = u32::from(self.rack_size());
                let mut below = None;
                while left > 0 {
                    let (mut most, mut count) = (0u128, 0u32);
                    for i in 0..len {
                        let m = multiplier(i);
                        if below.is_none_or(|below| m < below) {
                            if m > most {
                                (most, count) = (m, 0);
                            }
                            count += u32::from(m == most);
                        }
                    }
                    if count == 0 {
                        break;
                    }
                    let taken = count.min(left);
                    product = product.saturating_mul(most.saturating_pow(taken));
                    left -= taken;
                    below = Some(most);
                }
                lane_word_multiplier = lane_word_multiplier.max(product);
            }
        }
        let face = dim.rows.max(dim.cols) as u128 * tile_score
            + rack_size * tile_score * (tile_multiplier - 1);
        let bonus = (0..=u8::MAX)
            .map(|num_played| u128::from(self.num_played_bonus(num_played).unsigned_abs()))
            .max()
            .unwrap_or(0);
        face.saturating_mul(lane_word_multiplier)
            .saturating_add(
                rack_size
                    .saturating_mul(face)
                    .saturating_mul(word_multiplier),
            )
            .saturating_add(bonus)
    }

    #[inline]
    pub fn check_scores(&self) -> error::Returns<()> {
        let most = self.most_one_play_can_score();
        if most.saturating_mul(equity::SCALE as u128) > i32::MAX as u128 {
            return_error!(format!(
                "one play here can score {most} {}, past what a score holds",
                crate::text::plural(&most, "point", "points")
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn check_leaves(&self, (min_leave, max_leave): (i32, i32)) -> error::Returns<()> {
        let scale = i128::from(equity::SCALE);
        let most = self.most_one_play_can_score().min(i32::MAX as u128) as i128 * scale;
        let alphabet = self.alphabet();
        let score = |tile| i128::from(alphabet.score(tile).unsigned_abs());
        let total_face = (0..alphabet.len())
            .map(|tile| i128::from(alphabet.freq(tile)) * score(tile))
            .sum::<i128>();
        let rack_face =
            i128::from(self.rack_size()) * (0..alphabet.len()).map(score).max().unwrap_or(0);
        let play_out = 2 * scale * total_face;
        let penalty = i128::from(10 * equity::SCALE) + 2 * scale * rack_face;
        if most + i128::from(max_leave).max(play_out) > i128::from(i32::MAX)
            || -most + i128::from(min_leave).min(-penalty) < i128::from(i32::MIN)
        {
            return_error!(format!(
                "leaves from {min_leave} to {max_leave} {} can take an equity past what it holds",
                crate::text::plural(&max_leave, "millipoint", "millipoints")
            ));
        }
        Ok(())
    }

    // a leave table these rules can play with: no tile past this game's, and
    // values no equity outgrows (check_leaves)
    #[inline]
    pub fn check_klv<L: kwg::Node>(&self, klv: &klv::Klv<L>) -> error::Returns<()> {
        let alphabet_len = self.alphabet().len();
        if !klv.fits_alphabet(alphabet_len) {
            return_error!(format!(
                "the leaves have tiles past this game's {alphabet_len}"
            ));
        }
        let (lo, hi) = klv.leave_range();
        self.check_leaves((lo.raw(), hi.raw()))
    }

    // the tiles not on a board, by tile: what the game has, less what the
    // board holds (a blank as tile 0); a board holding more of a tile than the
    // game has is refused
    #[inline]
    pub fn tiles_off_board(&self, board_tiles: &[u8]) -> error::Returns<Vec<u8>> {
        let mut off_board = Vec::new();
        self.tiles_off_board_into(board_tiles, &mut off_board)?;
        Ok(off_board)
    }

    // the same, into off_board, whose memory is kept
    #[inline]
    pub fn tiles_off_board_into(
        &self,
        board_tiles: &[u8],
        off_board: &mut Vec<u8>,
    ) -> error::Returns<()> {
        self.tiles_off_board_of::<play_scorer::PlayScorer>(board_tiles, off_board)
    }

    // the same, of a game whose placed tiles S reads
    #[inline]
    pub fn tiles_off_board_of<S: play_scorer::Scores>(
        &self,
        board_tiles: &[u8],
        off_board: &mut Vec<u8>,
    ) -> error::Returns<()> {
        let alphabet = self.alphabet();
        off_board.clear();
        off_board.extend((0..alphabet.len()).map(|tile| alphabet.freq(tile)));
        for &tile in board_tiles {
            if tile != 0 {
                match off_board.get_mut(usize::from(S::held_tile(tile))) {
                    Some(count) if *count > 0 => *count -= 1,
                    _ => return_error!("the board holds more of a tile than the bag has".into()),
                }
            }
        }
        Ok(())
    }

    // takes a rack out of the tiles it is drawn from: no more tiles than a
    // rack holds, and none of a tile they have run out of
    #[inline]
    pub fn take_rack(&self, tiles: &mut [u8], rack: &[u8]) -> error::Returns<()> {
        if rack.len() > self.rack_size() as usize {
            return_error!("that is more tiles than a rack holds".into());
        }
        for &tile in rack {
            match tiles.get_mut(tile as usize) {
                Some(count) if *count > 0 => *count -= 1,
                _ => return_error!("the rack holds a tile that is all used up".into()),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[inline]
    fn each_bundled_game_is_refused_only_what_it_is_too_big_for() {
        for (name, make) in GAME_CONFIGS {
            for game_config in [make(), make().jumbled()] {
                for op in OPS {
                    let too_long_a_rack =
                        op == Op::Tables && game_config.rack_size() > racks::MAX_RACK_SIZE;
                    assert_eq!(
                        game_config.supports(op.clone()).is_err(),
                        too_long_a_rack,
                        "{name} {op:?}"
                    );
                }
            }
        }
        let mut three = make_english_game_config();
        let GameConfig::Static(rules) = &mut three;
        rules.num_players = 3;
        assert!(three.supports(Op::Endgame).is_ok());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        assert_eq!(
            racks::RackTable::write_krt(
                &klv,
                &make_hong_kong_english_game_config(),
                &mut Vec::new()
            )
            .unwrap_err()
            .to_string(),
            "a rack table holds racks of at most 8 tiles"
        );
    }

    #[test]
    #[inline]
    fn a_rack_comes_out_of_the_tiles_off_the_board() {
        let gc = make_english_game_config();
        let (a, z) = (1u8, 26u8);
        let freq = |tile| gc.alphabet().freq(tile);
        let mut board = vec![0u8; 225];
        board[112] = z;
        board[113] = 0x80 | a; // a blank played as A
        let mut off = gc.tiles_off_board(&board).unwrap();
        assert_eq!(
            (off[0], off[a as usize], off[z as usize]),
            (freq(0) - 1, freq(a), 0)
        );
        assert!(gc.take_rack(&mut off.clone(), &[z]).is_err());
        assert!(gc.take_rack(&mut off.clone(), &[a; 8]).is_err());
        gc.take_rack(&mut off, &[0, a, a]).unwrap();
        assert_eq!((off[0], off[a as usize]), (freq(0) - 2, freq(a) - 2));
        board[114] = z;
        assert!(gc.tiles_off_board(&board).is_err());
    }

    #[test]
    #[inline]
    fn a_leave_table_fits_the_game_only_with_its_tiles_and_values() {
        let gc = make_english_game_config();
        let load = |leaves: &[(&[u8], f32)]| {
            klv::kbwg_from_bytes_alloc(klv::make_klv2(leaves).to_vec()).unwrap()
        };
        let fits = load(&[(&[1], 1.5), (&[1, 26], -2.0), (&[0, 26], 30.0)]);
        assert_eq!(fits.max_tile(), Some(26));
        gc.check_klv(&fits).unwrap();
        // tile 27 is past english's 27 tiles (the blank and A to Z)
        let wider = load(&[(&[1], 1.5), (&[27], 2.0)]);
        assert_eq!(wider.max_tile(), Some(27));
        assert!(!wider.fits_alphabet(27));
        assert!(gc.check_klv(&wider).is_err());
        assert!(make_polish_game_config().check_klv(&wider).is_ok());
        // a value a klv holds, but no equity does once this game's best play
        // is added to it
        assert!(gc.check_klv(&load(&[(&[1], 2000000.0)])).is_ok());
        assert!(gc.check_klv(&load(&[(&[1], 2147000.0)])).is_err());
    }

    #[test]
    #[inline]
    fn a_long_overtime_is_still_a_penalty() {
        let gc = make_english_game_config();
        assert_eq!(gc.time_adjustment(i64::MAX), 0);
        assert_eq!(gc.time_adjustment(0), 0);
        assert_eq!(gc.time_adjustment(-1), -10);
        assert_eq!(gc.time_adjustment(-60000), -10);
        assert_eq!(gc.time_adjustment(-60001), -20);
        assert_eq!(gc.time_adjustment(-3277 * 60000), -32770);
        assert!(gc.time_adjustment(i64::MIN) < -32770);
    }

    #[test]
    #[inline]
    fn the_bonus_is_paid_for_a_full_rack_or_more() {
        for (gc, rack_size) in [
            (make_english_game_config(), 7),
            (make_hong_kong_english_game_config(), 9),
        ] {
            for num_played in 0..=u8::MAX {
                let bonus = if num_played >= rack_size { 50 } else { 0 };
                assert_eq!(gc.num_played_bonus(num_played), bonus, "{num_played}");
            }
        }
    }

    #[test]
    #[inline]
    fn a_bonus_table_gives_each_count_and_up_until_the_next() {
        let table = |s: &str| parse_num_played_bonus(s);
        let full = table("7:50").unwrap();
        assert_eq!((full[6], full[7], full[8], full[255]), (0, 50, 50, 50));
        let steps = table("7:30,8:40,9:50").unwrap();
        assert_eq!(
            (steps[6], steps[7], steps[8], steps[9], steps[255]),
            (0, 30, 40, 50, 50)
        );
        let exactly = table("7:50,8:0").unwrap();
        assert_eq!((exactly[6], exactly[7], exactly[8]), (0, 50, 0));
        assert_eq!(table("none").unwrap(), [0; 256]);
        // points below 0 are a penalty
        let penalty = table("4:10,6:-10").unwrap();
        assert_eq!(
            (penalty[3], penalty[4], penalty[5], penalty[6], penalty[255]),
            (0, 10, 10, -10, -10)
        );
        for (s, error) in [
            ("0:50", "a bonus is for 1 tile or more, not 0"),
            (
                "8:40,7:30",
                "the bonuses are in ascending order of tiles, not 7 after 8",
            ),
            (
                "7:50,7:25",
                "the bonuses are in ascending order of tiles, not 7 after 7",
            ),
            ("7", "a bonus is tiles:points, as in 7:50, not \"7\""),
        ] {
            assert_eq!(table(s).err().unwrap().to_string(), error, "{s}");
        }
        // a bonus past the rack is taken, and never paid: 9:50 under a rack of
        // 7 pays nothing for 7 tiles
        let past = Options {
            preset: Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[("played-bonus", "9:50")],
        }
        .make_game_config(&no_files)
        .unwrap();
        assert_eq!((past.rack_size(), past.num_played_bonus(7)), (7, 0));
    }

    // a file's name a preset file holds reads back as it was written, by the
    // preset's parts and as a game; a value with no quote and no backslash
    // reads as written
    #[test]
    fn a_preset_names_a_file_as_the_shell_reads_it() {
        let gc = make_english_game_config();
        let file_of = |text: &str| match preset_file_parts(std::path::Path::new("p.txt"), text) {
            Ok((PartSource::File(read), _)) => read,
            _ => panic!("{text}"),
        };
        for name in [
            "plain.txt",
            "in tiles.txt",
            " lead.txt",
            "trail.txt ",
            "it's \"a\" $b\\c.txt",
            "#x&~",
        ] {
            let tiles = std::path::Path::new(name);
            let text = preset_text_of(Source::File(tiles), Source::Name("standard"), &gc);
            assert_eq!(file_of(&text), tiles, "{text}");
            let read_file = |path: &std::path::Path| -> error::Returns<String> {
                if path == tiles {
                    Ok(include_str!("alphabets/english.txt").to_string())
                } else {
                    Err("no such file".into())
                }
            };
            let read = GameConfig::new_static_from_text(&text, &read_file).unwrap();
            assert!(same_game_config(&read, &gc), "{text}");
        }
        for (value, name) in [("in  tiles.txt", "in  tiles.txt"), ("a#b $c", "a#b $c")] {
            let text = format!("tiles-file {value}\nboard standard\n");
            assert_eq!(file_of(&text), std::path::Path::new(name));
        }
    }

    // the text write_preset_text writes, under a comment
    #[inline]
    fn preset_text_of(tiles: Source<'_>, board: Source<'_>, gc: &GameConfig) -> String {
        let mut text = String::from("# written by the test\n\n");
        write_preset_text((tiles, board), false, gc, &mut text).unwrap();
        text
    }

    #[inline]
    fn same_game_config(a: &GameConfig, b: &GameConfig) -> bool {
        let (alphabet, other_alphabet) = (a.alphabet(), b.alphabet());
        let (board_layout, other_board_layout) = (a.board_layout(), b.board_layout());
        let same_rules = match (a.game_rules(), b.game_rules()) {
            (GameRules::Classic, GameRules::Classic)
            | (GameRules::Jumbled, GameRules::Jumbled)
            | (GameRules::Woadwage, GameRules::Woadwage)
            | (GameRules::JumbledWoadwage, GameRules::JumbledWoadwage) => true,
            (GameRules::Classic, _)
            | (GameRules::Jumbled, _)
            | (GameRules::Woadwage, _)
            | (GameRules::JumbledWoadwage, _) => false,
        };
        same_rules
            && alphabet.len() == other_alphabet.len()
            && (0..alphabet.len()).all(|tile| {
                alphabet.of_board(tile) == other_alphabet.of_board(tile)
                    && alphabet.freq(tile) == other_alphabet.freq(tile)
                    && alphabet.score(tile) == other_alphabet.score(tile)
                    && alphabet.is_vowel(tile) == other_alphabet.is_vowel(tile)
            })
            && board_layout.dim().rows == other_board_layout.dim().rows
            && board_layout.dim().cols == other_board_layout.dim().cols
            && board_layout.star_row() == other_board_layout.star_row()
            && board_layout.star_col() == other_board_layout.star_col()
            && board_layout
                .premiums()
                .iter()
                .zip(other_board_layout.premiums())
                .all(|(p, q)| {
                    p.word_multiplier == q.word_multiplier && p.tile_multiplier == q.tile_multiplier
                })
            && a.rack_size() == b.rack_size()
            && (0..=u8::MAX).all(|n| a.num_played_bonus(n) == b.num_played_bonus(n))
            && a.num_players() == b.num_players()
            && a.num_passes_to_end() == b.num_passes_to_end()
            && a.challenges_are_passes() == b.challenges_are_passes()
            && a.num_zeros_to_end() == b.num_zeros_to_end()
            && a.zeros_can_end_empty_board() == b.zeros_can_end_empty_board()
            && a.exchanges_are_zeros() == b.exchanges_are_zeros()
            && a.exchanges_allowed_per_player() == b.exchanges_allowed_per_player()
            && a.exchange_tile_limit() == b.exchange_tile_limit()
            && a.going_out_doubles() == b.going_out_doubles()
    }

    #[inline]
    fn no_files(path: &std::path::Path) -> error::Returns<String> {
        Err(format!("no file {}", error::ShellWord(path)).into())
    }

    #[test]
    #[inline]
    fn every_bundled_game_is_found_by_its_name() {
        for (i, (name, make)) in GAME_CONFIGS.iter().enumerate() {
            assert!(
                i == 0 || GAME_CONFIGS[i - 1].0 < *name,
                "{name} is out of order"
            );
            let gc = make_game_config_by_name(name).unwrap();
            assert_eq!(gc.rack_size(), make().rack_size(), "{name}");
            assert_eq!(
                gc.alphabet().num_tiles(),
                make().alphabet().num_tiles(),
                "{name}"
            );
        }
        assert!(make_game_config_by_name("klingon").is_none());
    }

    #[test]
    #[inline]
    fn every_bundled_game_reads_back_from_its_text() {
        for (name, make) in GAME_CONFIGS {
            let gc = make();
            let (tiles, board) = bundled_parts(name);
            let text = preset_text_of(Source::Name(tiles), Source::Name(board), &gc);
            let read = GameConfig::new_static_from_text(&text, &no_files).unwrap();
            assert!(same_game_config(&read, &gc), "{name}");
        }
        let gc = make_jumbled_english_game_config();
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &gc);
        let read = GameConfig::new_static_from_text(&text, &no_files).unwrap();
        assert!(same_game_config(&read, &gc), "jumbled");
        assert!(!same_game_config(&read, &make_english_game_config()));
        // with windows or classic mac line endings too
        for ending in ["\r\n", "\r"] {
            let read =
                GameConfig::new_static_from_text(&text.replace('\n', ending), &no_files).unwrap();
            assert!(same_game_config(&read, &gc), "{ending:?}");
        }
    }

    // the rules keys of a preset file are those of RULES_KEYS, and each one
    // given as an option sets what it sets in a file: every bundled game is
    // made again from english with its tiles, its board, and every rules key
    // of its text as an option
    #[test]
    #[inline]
    fn every_rules_key_sets_as_an_option_what_it_sets_in_a_file() {
        for (name, make) in GAME_CONFIGS {
            let gc = make();
            let (tiles, board) = bundled_parts(name);
            let text = preset_text_of(Source::Name(tiles), Source::Name(board), &gc);
            let keys = (text.lines())
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(|line| line.split_once(' ').unwrap())
                .filter(|&(key, _)| !["tiles", "board", "coordinates"].contains(&key))
                .collect::<Vec<_>>();
            let mut sorted_keys = keys.iter().map(|&(key, _)| key).collect::<Vec<_>>();
            sorted_keys.sort_unstable();
            let mut rules_keys = RULES_KEYS.iter().map(|r| r.key).collect::<Vec<_>>();
            rules_keys.sort_unstable();
            assert_eq!(sorted_keys, rules_keys, "{name}");
            let made = Options {
                preset: Source::Name("english"),
                tiles: Some(Source::Name(tiles)),
                board: Some(Source::Name(board)),
                keys: &keys,
            }
            .make_game_config(&no_files)
            .unwrap();
            assert!(same_game_config(&made, &gc), "{name}");
        }
        let unknown = Options {
            preset: Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[("rack-sizes", "7")],
        }
        .make_game_config(&no_files)
        .err()
        .unwrap()
        .to_string();
        assert_eq!(unknown, "rack-sizes is not a preset key");
        // values are read as a preset file reads them
        for (key, value, error) in [
            (
                "rack-size",
                "seven",
                "rack-size \"seven\": invalid digit found in string",
            ),
            (
                "rules",
                "chess",
                "\"chess\" is not classic, jumbled, woadwage, or jumbled-woadwage",
            ),
            ("going-out-doubles", "maybe", "\"maybe\" is not yes or no"),
        ] {
            let refused = Options {
                preset: Source::Name("english"),
                tiles: None,
                board: None,
                keys: &[(key, value)],
            }
            .make_game_config(&no_files)
            .err()
            .unwrap()
            .to_string();
            assert_eq!(refused, error, "{key}");
        }
    }

    #[test]
    #[inline]
    fn a_jumbled_game_is_its_classic_one_under_the_jumbled_rules() {
        let mut classic = 0;
        for (name, make) in GAME_CONFIGS {
            let gc = make();
            match gc.game_rules() {
                GameRules::Classic => {}
                GameRules::Jumbled | GameRules::JumbledWoadwage | GameRules::Woadwage => continue,
            }
            classic += 1;
            let board = if name.starts_with("super-") {
                "super"
            } else {
                "standard"
            };
            let text = preset_text_of(Source::Name(name), Source::Name(board), &gc)
                .replace("rules classic", "rules jumbled");
            let read = GameConfig::new_static_from_text(&text, &no_files).unwrap();
            assert!(same_game_config(&gc.jumbled(), &read), "{name}");
            assert!(!same_game_config(&gc.jumbled(), &gc), "{name}");
        }
        assert!(classic > 0);
    }

    #[test]
    #[inline]
    fn a_woadwage_game_is_its_classic_one_under_the_woadwage_rules() {
        let gc = make_english_game_config();
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &gc)
            .replace("rules classic", "rules woadwage");
        let read = GameConfig::new_static_from_text(&text, &no_files).unwrap();
        assert!(same_game_config(&gc.woadwage(), &read));
        assert!(same_game_config(
            &make_woadwage_english_game_config(),
            &read
        ));
        assert!(!same_game_config(&gc, &read));
        assert!(!same_game_config(&gc.jumbled(), &read));
        assert!(matches!(read.game_rules(), GameRules::Woadwage));
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &read);
        assert!(text.contains("\nrules woadwage\n"));
        let options = |rules| Options {
            preset: Source::Name("english"),
            tiles: None,
            board: None,
            keys: rules,
        };
        let woadwage = options(&[("rules", "woadwage")])
            .make_game_config(&no_files)
            .unwrap();
        assert!(same_game_config(&woadwage, &read));
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &gc)
            .replace("rules classic", "rules both");
        assert!(GameConfig::new_static_from_text(&text, &no_files).is_err());
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &gc)
            .replace("rules classic", "rules jumbled-woadwage");
        let read = GameConfig::new_static_from_text(&text, &no_files).unwrap();
        assert!(matches!(read.game_rules(), GameRules::JumbledWoadwage));
        assert!(same_game_config(&gc.jumbled_woadwage(), &read));
        assert!(same_game_config(
            &make_jumbled_woadwage_english_game_config(),
            &read
        ));
        assert!(!same_game_config(&gc, &read));
        assert!(!same_game_config(&gc.jumbled(), &read));
        assert!(!same_game_config(&gc.woadwage(), &read));
        let text = preset_text_of(Source::Name("english"), Source::Name("standard"), &read);
        assert!(text.contains("\nrules jumbled-woadwage\n"));
        let both = options(&[("rules", "jumbled-woadwage")])
            .make_game_config(&no_files)
            .unwrap();
        assert!(same_game_config(&both, &read));
    }

    #[test]
    #[inline]
    fn a_preset_reads_its_tiles_and_board_through_the_given_reader() {
        let gc = make_punctured_english_game_config();
        let tiles = "?\t?\t2\t0\t0\t0\t0\nA\ta\t98\t1\t1\t0\t0\n";
        let board = "star 1 1\n|# #|\n|   |\n|#-#|\n";
        let files = |path: &std::path::Path| -> error::Returns<String> {
            match path.to_str().unwrap_or_default() {
                "tiles.txt" => Ok(tiles.to_string()),
                "board.txt" => Ok(board.to_string()),
                _ => no_files(path),
            }
        };
        let text = preset_text_of(
            Source::File(std::path::Path::new("tiles.txt")),
            Source::File(std::path::Path::new("board.txt")),
            &gc,
        );
        let read = GameConfig::new_static_from_text(&text, &files).unwrap();
        assert_eq!(read.alphabet().len(), 2);
        assert_eq!(read.alphabet().num_tiles(), 100);
        assert_eq!(read.board_layout().dim().rows, 3);
        assert_eq!(read.board_layout().star_col(), 1);
        assert!(GameConfig::new_static_from_text(&text, &no_files).is_err());
        // tiles and board take a bundled name only, tiles-file and board-file
        // a file only, and each part is given by one of its two keys
        for (old, new, error) in [
            (
                "tiles-file \"tiles.txt\"\n",
                "tiles tiles.txt\n",
                "\"tiles.txt\" is not bundled tiles (",
            ),
            (
                "board-file \"board.txt\"\n",
                "board board.txt\n",
                "\"board.txt\" is not a bundled board (",
            ),
            (
                "tiles-file \"tiles.txt\"\n",
                "tiles-file english\n",
                "\"english\" is not a readable file",
            ),
            (
                "board-file \"board.txt\"\n",
                "board-file standard\n",
                "\"standard\" is not a readable file",
            ),
            (
                "tiles-file \"tiles.txt\"\n",
                "tiles-file tiles.txt\ntiles english\n",
                "tiles and tiles-file are both given",
            ),
            (
                "board-file \"board.txt\"\n",
                "",
                "board or board-file is missing",
            ),
        ] {
            assert_eq!(text.matches(old).count(), 1, "{old:?}");
            let refused = GameConfig::new_static_from_text(&text.replace(old, new), &files)
                .err()
                .unwrap()
                .to_string();
            assert!(refused.starts_with(error), "{refused}");
        }
    }

    #[test]
    #[inline]
    fn a_preset_file_that_cannot_be_played_is_refused() {
        let good = preset_text_of(
            Source::Name("english"),
            Source::Name("standard"),
            &make_english_game_config(),
        );
        assert!(GameConfig::new_static_from_text(&good, &no_files).is_ok());
        let edits: &[(&str, &str)] = &[
            ("rack-size 7\n", ""),
            ("rack-size 7\n", "rack-size 7\nrack-size 7\n"),
            ("rack-size 7\n", "rack-size 7\nrack-sizes 7\n"),
            ("rack-size 7\n", "rack-size seven\n"),
            ("rack-size 7\n", "rack-size 0\n"),
            ("rack-size 7\n", "rack-size\n"),
            ("rules classic\n", "rules chess\n"),
            ("played-bonus 7:50\n", "played-bonus 0:50\n"),
            ("played-bonus 7:50\n", "played-bonus 7:50,7:25\n"),
            ("played-bonus 7:50\n", "played-bonus 7\n"),
            ("players 2\n", "players 0\n"),
            (
                "challenges-are-passes no\n",
                "challenges-are-passes maybe\n",
            ),
            ("exchanges unlimited\n", "exchanges -1\n"),
            ("exchange-limit 7\n", "exchange-limit 0\n"),
            ("tiles english\n", "tiles klingon\n"),
            ("board standard\n", "board round\n"),
            ("going-out-doubles yes\n", ""),
        ];
        for (old, new) in edits {
            assert_eq!(good.matches(old).count(), 1, "{old:?}");
            let text = good.replace(old, new);
            assert!(
                GameConfig::new_static_from_text(&text, &no_files).is_err(),
                "{new:?}"
            );
        }
        let no_bonus = good.replace("played-bonus 7:50\n", "played-bonus none\n");
        let read = GameConfig::new_static_from_text(&no_bonus, &no_files).unwrap();
        assert_eq!(read.num_played_bonus(7), 0);
        // every key given, none taken as a default
        let missing = good.replace("going-out-doubles yes\n", "");
        let e = GameConfig::new_static_from_text(&missing, &no_files)
            .err()
            .unwrap();
        assert_eq!(e.to_string(), "going-out-doubles is missing");
    }

    #[test]
    #[inline]
    fn a_game_file_error_says_where_in_plain_text() {
        let good = preset_text_of(
            Source::Name("english"),
            Source::Name("standard"),
            &make_english_game_config(),
        );
        let seven = good.replace("rack-size 7\n", "rack-size seven\n");
        let e = GameConfig::new_static_from_text(&seven, &no_files)
            .err()
            .unwrap();
        assert_eq!(
            e.to_string(),
            "rack-size \"seven\": invalid digit found in string"
        );
        assert_eq!(format!("{e:?}"), e.to_string());
        let bonus = good.replace("played-bonus 7:50\n", "played-bonus 7\n");
        let e = GameConfig::new_static_from_text(&bonus, &no_files)
            .err()
            .unwrap();
        assert_eq!(
            e.to_string(),
            "a bonus is tiles:points, as in 7:50, not \"7\""
        );
    }

    #[test]
    #[inline]
    fn a_game_one_play_of_which_could_overflow_a_score_is_refused() {
        for (name, make) in GAME_CONFIGS {
            let gc = make();
            assert!(gc.check_scores().is_ok(), "{name}");
            assert!(gc.check_leaves((-100000, 100000)).is_ok(), "{name}");
            assert!(gc.check_leaves((i32::MIN, 0)).is_err(), "{name}");
            assert!(gc.check_leaves((0, i32::MAX)).is_err(), "{name}");
        }
        let quadruple_words = format!(
            "star 63 63\n{}",
            format!("|{}|\n", "~".repeat(127)).repeat(127)
        );
        let files = |path: &std::path::Path| -> error::Returns<String> {
            match path.to_str().unwrap_or_default() {
                "board.txt" => Ok(quadruple_words.clone()),
                _ => no_files(path),
            }
        };
        let text = preset_text_of(
            Source::Name("english"),
            Source::File(std::path::Path::new("board.txt")),
            &make_english_game_config(),
        );
        assert!(GameConfig::new_static_from_text(&text, &files).is_err());
        let text = preset_text_of(
            Source::Name("english"),
            Source::Name("super"),
            &make_english_game_config(),
        );
        assert!(GameConfig::new_static_from_text(&text, &files).is_ok());
    }

    #[test]
    #[inline]
    fn an_option_overrides_its_part_of_the_preset() {
        let options = Options {
            preset: Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[] as &[(&str, &str)],
        };
        let gc = options.make_game_config(&no_files).unwrap();
        assert!(same_game_config(&gc, &make_english_game_config()));
        let jumbled = Options {
            preset: Source::Name("super-english"),
            tiles: None,
            board: None,
            keys: &[("rules", "jumbled")],
        };
        let gc = jumbled.make_game_config(&no_files).unwrap();
        assert!(same_game_config(
            &gc,
            &make_jumbled_super_english_game_config()
        ));
        let every_field = Options {
            preset: Source::Name("hong-kong-english"),
            tiles: Some(Source::Name("english")),
            board: Some(Source::Name("super")),
            keys: &[
                ("rack-size", "8"),
                ("players", "3"),
                ("played-bonus", "7:25,8:50"),
                ("zeros-to-end", "4"),
                ("passes-to-end", "2"),
                ("exchange-limit", "3"),
                ("exchanges", "5"),
            ],
        };
        let gc = every_field.make_game_config(&no_files).unwrap();
        assert_eq!(gc.alphabet().num_tiles(), 100);
        assert_eq!(gc.board_layout().dim().rows, 21);
        assert_eq!(gc.rack_size(), 8);
        assert_eq!(gc.num_players(), 3);
        assert_eq!(gc.num_played_bonus(7), 25);
        assert_eq!(gc.num_played_bonus(8), 50);
        assert_eq!(gc.num_played_bonus(9), 50);
        assert_eq!(gc.num_zeros_to_end(), 4);
        assert_eq!(gc.num_passes_to_end(), 2);
        assert_eq!(gc.exchange_tile_limit(), 3);
        assert_eq!(gc.exchanges_allowed_per_player(), 5);
        let unknown = Options {
            preset: Source::Name("chess"),
            tiles: None,
            board: None,
            keys: &[] as &[(&str, &str)],
        };
        let unread = unknown
            .make_game_config(&no_files)
            .err()
            .unwrap()
            .to_string();
        assert!(
            unread.starts_with("\"chess\" is not a bundled preset"),
            "{unread}"
        );
        let preset_text = preset_text_of(
            Source::Name("english"),
            Source::Name("standard"),
            &make_spanish_game_config(),
        );
        let files = |path: &std::path::Path| -> error::Returns<String> {
            match path.to_str().unwrap_or_default() {
                "spanish-ish.txt" => Ok(preset_text.clone()),
                _ => no_files(path),
            }
        };
        let from_file = || Options {
            preset: Source::File(std::path::Path::new("spanish-ish.txt")),
            tiles: None,
            board: None,
            keys: &[("exchanges", "unlimited")],
        };
        let gc = from_file().make_game_config(&files).unwrap();
        assert_eq!(gc.exchange_tile_limit(), 1);
        assert_eq!(gc.exchanges_allowed_per_player(), i16::MAX);
        assert!(gc.challenges_are_passes());
        assert_eq!(gc.alphabet().num_tiles(), 100);
        // a name is never read as a file, and a file never taken as a name
        let unread = Options {
            preset: Source::Name("spanish-ish.txt"),
            ..from_file()
        }
        .make_game_config(&files)
        .err()
        .unwrap()
        .to_string();
        assert!(
            unread.starts_with("\"spanish-ish.txt\" is not a bundled preset (catalan, "),
            "{unread}"
        );
        let unread = Options {
            preset: Source::File(std::path::Path::new("english")),
            ..from_file()
        }
        .make_game_config(&files)
        .err()
        .unwrap()
        .to_string();
        assert!(
            unread.starts_with("\"english\" is not a readable file"),
            "{unread}"
        );
        let unread = Options {
            tiles: Some(Source::Name("spanish-ish.txt")),
            ..from_file()
        }
        .make_game_config(&files)
        .err()
        .unwrap()
        .to_string();
        assert!(
            unread.starts_with("\"spanish-ish.txt\" is not bundled tiles (catalan, "),
            "{unread}"
        );
        let unread = Options {
            tiles: Some(Source::File(std::path::Path::new("english"))),
            ..from_file()
        }
        .make_game_config(&files)
        .err()
        .unwrap()
        .to_string();
        assert!(
            unread.starts_with("\"english\" is not a readable file"),
            "{unread}"
        );
    }

    #[test]
    #[inline]
    fn a_preset_file_reads_its_parts_next_to_it() {
        let preset_text = preset_text_of(
            Source::File(std::path::Path::new("tiles.txt")),
            Source::File(std::path::Path::new("board.txt")),
            &make_english_game_config(),
        );
        let tiles = "?\t?\t2\t0\t0\t0\t0\nA\ta\t98\t1\t1\t0\t0\n";
        let board = "star 1 1\n|# #|\n|   |\n|#-#|\n";
        let broken_text = preset_text_of(
            Source::File(std::path::Path::new("tiles.txt")),
            Source::File(std::path::Path::new("nowhere.txt")),
            &make_english_game_config(),
        );
        let is = |path: &std::path::Path, file: &str| path == std::path::Path::new(file);
        let files = |path: &std::path::Path| -> error::Returns<String> {
            if is(path, "games/small.txt") {
                Ok(preset_text.clone())
            } else if is(path, "games/broken.txt") {
                Ok(broken_text.clone())
            } else if is(path, "games/tiles.txt") {
                Ok(tiles.to_string())
            } else if is(path, "games/board.txt") {
                Ok(board.to_string())
            } else {
                no_files(path)
            }
        };
        let in_a_folder = Options {
            preset: Source::File(std::path::Path::new("games/small.txt")),
            tiles: None,
            board: None,
            keys: &[] as &[(&str, &str)],
        };
        let gc = in_a_folder.make_game_config(&files).unwrap();
        assert_eq!(gc.alphabet().num_tiles(), 100);
        assert_eq!(gc.board_layout().dim().rows, 3);
        // an option's file is read as given, not next to the preset file, and
        // its name is never read as a file
        let board_named_here = |board| Options {
            preset: Source::File(std::path::Path::new("games/small.txt")),
            tiles: None,
            board: Some(board),
            keys: &[] as &[(&str, &str)],
        };
        let unread = board_named_here(Source::File(std::path::Path::new("board.txt")))
            .make_game_config(&files)
            .err()
            .unwrap()
            .to_string();
        assert!(
            unread.starts_with("\"board.txt\" is not a readable file"),
            "{unread}"
        );
        let unread = board_named_here(Source::Name("games/board.txt"))
            .make_game_config(&files)
            .err()
            .unwrap()
            .to_string();
        assert!(
            unread.starts_with("\"games/board.txt\" is not a bundled board (standard, super)"),
            "{unread}"
        );
        let gc = board_named_here(Source::File(std::path::Path::new("games/board.txt")))
            .make_game_config(&files)
            .unwrap();
        assert_eq!(gc.board_layout().dim().rows, 3);
        let unread = board_named_here(Source::File(std::path::Path::new("standard")))
            .make_game_config(&files)
            .err()
            .unwrap()
            .to_string();
        assert!(
            unread.starts_with("\"standard\" is not a readable file"),
            "{unread}"
        );
        let broken = Options {
            preset: Source::File(std::path::Path::new("games/broken.txt")),
            tiles: None,
            board: None,
            keys: &[] as &[(&str, &str)],
        };
        let unread = broken.make_game_config(&files).err().unwrap().to_string();
        assert!(unread.starts_with("\"games/broken.txt\": "), "{unread}");
        assert!(
            unread.contains("nowhere.txt\" is not a readable file"),
            "{unread}"
        );
    }
}
