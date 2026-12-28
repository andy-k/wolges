// Copyright (C) 2020-2027 Andy Kurnia.

use super::{equity, error, game_config, klv, kwg, movegen, play_scorer};

// note: only this representation uses -1i8 for blank-as-A (in "board" input
// and "word" response for "action":"play"). everywhere else, use 0x81u8.

#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(tag = "action")]
pub enum JsonPlay {
    #[serde(rename = "exchange")]
    Exchange { tiles: Box<[u8]> },
    #[serde(rename = "play")]
    Play {
        down: bool,
        lane: i8,
        idx: i8,
        word: Box<[i8]>,
        score: i32,
    },
}

impl JsonPlay {
    // a play in the numbers of its game's scorer
    #[inline(always)]
    pub fn of<S: play_scorer::Scores>(play: &movegen::Play) -> Self {
        match &play {
            movegen::Play::Exchange { tiles } => {
                // tiles: array of numbers. 0 for blank, 1 for A.
                Self::Exchange {
                    tiles: tiles[..].into(),
                }
            }
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } => {
                // turn 0x81u8, 0x82u8 into -1i8, -2i8
                let word_played = word.iter().map(|&x| S::number_of(x)).collect::<Vec<i8>>();
                // across plays: down=false, lane=row, idx=col (0-based).
                // down plays: down=true, lane=col, idx=row (0-based).
                // word: 0 for play-through, 1 for A, -1 for blank-as-A.
                Self::Play {
                    down: *down,
                    lane: *lane,
                    idx: *idx,
                    word: word_played.into(),
                    score: score.descaled().raw(),
                }
            }
        }
    }

    #[inline(always)]
    pub fn play<S: play_scorer::Scores>(&self) -> movegen::Play {
        match self {
            Self::Exchange { tiles } => {
                // tiles: array of numbers. 0 for blank, 1 for A.
                movegen::Play::Exchange {
                    tiles: tiles[..].into(),
                }
            }
            Self::Play {
                down,
                lane,
                idx,
                word,
                score,
            } => {
                // turn -1i8, -2i8 into 0x81u8, 0x82u8
                let word_played = word.iter().map(|&x| S::tile_of(x)).collect::<Vec<u8>>();
                // across plays: down=false, lane=row, idx=col (0-based).
                // down plays: down=true, lane=col, idx=row (0-based).
                // word: 0 for play-through, 1 for A, -1 for blank-as-A.
                movegen::Play::Place {
                    down: *down,
                    lane: *lane,
                    idx: *idx,
                    word: word_played[..].into(),
                    score: equity::Points::new(*score).scaled(),
                }
            }
        }
    }
}

impl From<&movegen::Play> for JsonPlay {
    #[inline(always)]
    fn from(play: &movegen::Play) -> Self {
        Self::of::<play_scorer::PlayScorer>(play)
    }
}

// a tile as JsonPlay's word writes it: 0x81u8, 0x82u8 turned into -1i8, -2i8
#[inline(always)]
pub(crate) fn signed_tile(x: u8) -> i8 {
    if x & 0x80 != 0 {
        -((x & !0x80) as i8)
    } else {
        x as i8
    }
}

// signed_tile taken back
#[inline(always)]
pub(crate) fn placed_tile(x: i8) -> u8 {
    if x < 0 {
        0x80 | x.unsigned_abs()
    } else {
        x as u8
    }
}

// a play as JsonPlay writes it, read where it is held, so that writing it
// copies no tiles: its word and score as movegen::Play holds them
pub enum JsonPlayRef<'a, S = play_scorer::PlayScorer> {
    Exchange {
        tiles: &'a [u8],
    },
    Play {
        down: bool,
        lane: i8,
        idx: i8,
        word: NumberedWord<'a, S>,
        score: equity::Equity,
    },
}

impl<'a, S> From<&'a movegen::Play> for JsonPlayRef<'a, S> {
    #[inline(always)]
    fn from(play: &'a movegen::Play) -> Self {
        match play {
            movegen::Play::Exchange { tiles } => Self::Exchange { tiles },
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } => Self::Play {
                down: *down,
                lane: *lane,
                idx: *idx,
                word: word[..].into(),
                score: *score,
            },
        }
    }
}

// a word's tiles as JsonPlay's word writes them
pub struct NumberedWord<'a, S>(&'a [u8], std::marker::PhantomData<S>);

impl<'a, S> From<&'a [u8]> for NumberedWord<'a, S> {
    #[inline(always)]
    fn from(word: &'a [u8]) -> Self {
        Self(word, std::marker::PhantomData)
    }
}

struct TileNumber(i8);

impl serde::Serialize for TileNumber {
    #[inline(always)]
    fn serialize<W: serde::Serializer>(&self, serializer: W) -> Result<W::Ok, W::Error> {
        serializer.serialize_i8(self.0)
    }
}

impl<S: play_scorer::Scores> serde::Serialize for NumberedWord<'_, S> {
    #[inline(always)]
    fn serialize<W: serde::Serializer>(&self, serializer: W) -> Result<W::Ok, W::Error> {
        serializer.collect_seq(self.0.iter().map(|&x| TileNumber(S::number_of(x))))
    }
}

impl<S: play_scorer::Scores> JsonPlayRef<'_, S> {
    fn num_fields(&self) -> usize {
        match self {
            Self::Exchange { .. } => 2,
            Self::Play { .. } => 6,
        }
    }

    // the fields JsonPlay's derive writes, in its order, its tag first
    #[inline(always)]
    fn write_fields<W: serde::ser::SerializeStruct>(&self, play: &mut W) -> Result<(), W::Error> {
        match self {
            Self::Exchange { tiles } => {
                play.serialize_field("action", "exchange")?;
                play.serialize_field("tiles", tiles)
            }
            Self::Play {
                down,
                lane,
                idx,
                word,
                score,
            } => {
                play.serialize_field("action", "play")?;
                play.serialize_field("down", down)?;
                play.serialize_field("lane", lane)?;
                play.serialize_field("idx", idx)?;
                play.serialize_field("word", word)?;
                play.serialize_field("score", &score.descaled().raw())
            }
        }
    }
}

impl<S: play_scorer::Scores> serde::Serialize for JsonPlayRef<'_, S> {
    fn serialize<W: serde::Serializer>(&self, serializer: W) -> Result<W::Ok, W::Error> {
        use serde::ser::SerializeStruct;
        let mut play = serializer.serialize_struct("JsonPlay", self.num_fields())?;
        self.write_fields(&mut play)?;
        play.end()
    }
}

impl From<&JsonPlay> for movegen::Play {
    #[inline(always)]
    fn from(play: &JsonPlay) -> Self {
        play.play::<play_scorer::PlayScorer>()
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct JsonPlayWithEquity {
    #[serde(serialize_with = "equity_as_printed")]
    pub equity: f64,
    #[serde(flatten)]
    pub play: JsonPlay,
}

// an equity in json as its shortest decimal, "32" for a whole one where serde
// would write "32.0"; one that is not finite stays serde's null
fn equity_as_printed<S: serde::Serializer>(equity: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if equity.is_finite() && equity.fract() == 0.0 && equity.abs() < i64::MAX as f64 {
        serializer.serialize_i64(*equity as i64)
    } else {
        serializer.serialize_f64(*equity)
    }
}

impl From<&movegen::ValuedMove> for JsonPlayWithEquity {
    #[inline(always)]
    fn from(play: &movegen::ValuedMove) -> Self {
        Self {
            equity: play.equity.as_f64(),
            play: (&play.play).into(),
        }
    }
}

// a valued play as JsonPlayWithEquity writes it, read where it is held
pub struct JsonPlayRefWithEquity<'a, S = play_scorer::PlayScorer> {
    pub equity: f64,
    pub play: JsonPlayRef<'a, S>,
}

struct EquityAsPrinted(f64);

impl serde::Serialize for EquityAsPrinted {
    #[inline(always)]
    fn serialize<W: serde::Serializer>(&self, serializer: W) -> Result<W::Ok, W::Error> {
        equity_as_printed(&self.0, serializer)
    }
}

impl<S: play_scorer::Scores> serde::Serialize for JsonPlayRefWithEquity<'_, S> {
    fn serialize<W: serde::Serializer>(&self, serializer: W) -> Result<W::Ok, W::Error> {
        use serde::ser::SerializeStruct;
        let fields = 1 + self.play.num_fields();
        let mut play = serializer.serialize_struct("JsonPlayWithEquity", fields)?;
        play.serialize_field("equity", &EquityAsPrinted(self.equity))?;
        self.play.write_fields(&mut play)?;
        play.end()
    }
}

impl<'a, S> From<&'a movegen::ValuedMove> for JsonPlayRefWithEquity<'a, S> {
    #[inline(always)]
    fn from(play: &'a movegen::ValuedMove) -> Self {
        Self {
            equity: play.equity.as_f64(),
            play: (&play.play).into(),
        }
    }
}

impl TryFrom<&JsonPlayWithEquity> for movegen::ValuedMove {
    type Error = crate::error::BoxAnyError;

    #[inline(always)]
    fn try_from(play: &JsonPlayWithEquity) -> Result<Self, Self::Error> {
        let millis = (play.equity * f64::from(equity::SCALE)).round();
        if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&millis) {
            crate::return_error!(format!("play equity is out of range: {}", play.equity));
        }
        Ok(Self {
            equity: equity::Equity::new(millis as i32),
            play: (&play.play).into(),
        })
    }
}

pub struct Kibitzer {
    pub available_tally: Vec<u8>,
    pub board_tiles: Vec<u8>,
}

impl Kibitzer {
    pub fn new() -> Self {
        Self {
            available_tally: Vec::new(),
            board_tiles: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn prepare(
        &mut self,
        game_config: &game_config::GameConfig,
        rack: &[u8],
        signed_board_tiles: &[Vec<i8>],
    ) -> error::Returns<()> {
        self.prepare_of::<play_scorer::PlayScorer>(game_config, rack, signed_board_tiles)
    }

    #[inline(always)]
    pub fn prepare_of<S: play_scorer::Scores>(
        &mut self,
        game_config: &game_config::GameConfig,
        rack: &[u8],
        signed_board_tiles: &[Vec<i8>],
    ) -> error::Returns<()> {
        let alphabet = game_config.alphabet();
        let alphabet_len_without_blank = alphabet.len() - 1;

        self.available_tally.resize(alphabet.len() as usize, 0);
        for tile in 0..alphabet.len() {
            self.available_tally[tile as usize] = alphabet.freq(tile);
        }

        for &tile in rack {
            if tile > alphabet_len_without_blank {
                return_error!(format!(
                    "rack has invalid tile {tile}, alphabet size is {alphabet_len_without_blank}"
                ));
            }
            if self.available_tally[tile as usize] > 0 {
                self.available_tally[tile as usize] -= 1;
            } else {
                return_error!(format!(
                    "too many tile {} (bag contains only {})",
                    tile,
                    alphabet.freq(tile),
                ));
            }
        }

        let expected_dim = game_config.board_layout().dim();
        if signed_board_tiles.len() != expected_dim.rows as usize {
            return_error!(format!(
                "board: need {} {}, found {} {}",
                expected_dim.rows,
                crate::text::plural(&expected_dim.rows, "row", "rows"),
                signed_board_tiles.len(),
                crate::text::plural(&signed_board_tiles.len(), "row", "rows")
            ));
        }
        for (row_num, row) in (0..).zip(signed_board_tiles.iter()) {
            if row.len() != expected_dim.cols as usize {
                return_error!(format!(
                    "board row {} (0-based): need {} {}, found {} {}",
                    row_num,
                    expected_dim.cols,
                    crate::text::plural(&expected_dim.cols, "col", "cols"),
                    row.len(),
                    crate::text::plural(&row.len(), "col", "cols")
                ));
            }
        }
        self.board_tiles.clear();
        self.board_tiles
            .reserve((expected_dim.rows as usize) * (expected_dim.cols as usize));
        for (row_num, row) in (0..).zip(signed_board_tiles.iter()) {
            let from = self.board_tiles.len();
            // turn -1i8, -2i8 into 0x81u8, 0x82u8
            (self.board_tiles).extend(row.iter().map(|&signed_tile| S::tile_of(signed_tile)));
            let row = row.iter().zip(&self.board_tiles[from..]);
            for (col_num, (&signed_tile, &placed)) in (0..).zip(row) {
                if placed == 0 {
                    continue;
                }
                if alphabet.is_of_board(placed) {
                    let tile = S::held_tile(placed);
                    if self.available_tally[tile as usize] > 0 {
                        self.available_tally[tile as usize] -= 1;
                    } else {
                        return_error!(format!(
                            "too many tile {} (bag contains only {})",
                            tile,
                            alphabet.freq(tile),
                        ));
                    }
                } else {
                    return_error!(format!(
                        "board row {row_num} col {col_num} (0-based): invalid tile {signed_tile}, alphabet size is {alphabet_len_without_blank}"
                    ));
                }
            }
        }

        Ok(())
    }
}

impl Default for Kibitzer {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

// tile numbering follows alphabet order (not necessarily unicode order).
// rack: array of numbers. 0 for blank, 1 for A.
// board: 2D array of numbers. 0 for empty, 1 for A, -1 for blank-as-A.
// count: maximum number of moves returned.
// (note: equal moves are not stably sorted;
//  different counts may tie-break the last move differently.)
#[derive(serde::Deserialize)]
pub struct Question {
    pub rack: Vec<u8>,
    #[serde(rename = "board")]
    pub board_tiles: Vec<Vec<i8>>,
    #[serde(rename = "count")]
    pub max_gen: usize,
}

impl Question {
    // name: a json file, - for stdin
    pub fn read(name: &str) -> error::Returns<Self> {
        Ok(serde_json::from_str(&if name == "-" {
            std::io::read_to_string(std::io::stdin())?
        } else {
            std::fs::read_to_string(name)?
        })?)
    }
}

// the question's best moves as json
pub fn answer<M: movegen::Moves, N: kwg::Node, L: kwg::Node>(
    game_config: &game_config::GameConfig,
    vocab: &movegen::Vocab<N>,
    klv: &klv::Klv<L>,
    question: &Question,
) -> error::Returns<serde_json::Value> {
    let mut kibitzer = Kibitzer::new();
    kibitzer.prepare_of::<M::Scorer>(game_config, &question.rack, &question.board_tiles)?;
    let mut move_generator = M::new_in(game_config);
    move_generator.gen_best::<false, N, L>(
        &movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::new(
                &kibitzer.board_tiles,
                game_config,
                vocab,
                klv,
            ),
            rack: &question.rack,
            max_gen: question.max_gen,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        },
        None,
    )?;
    moves_json(move_generator.plays())
}

#[inline]
pub fn moves_json(plays: &[movegen::ValuedMove]) -> error::Returns<serde_json::Value> {
    let result = plays
        .iter()
        .map(|x| x.into())
        .collect::<Vec<JsonPlayWithEquity>>();
    Ok(serde_json::to_value(result)?)
}

#[cfg(test)]
mod tests {
    use super::{
        JsonPlay, JsonPlayRef, JsonPlayRefWithEquity, JsonPlayWithEquity, equity, movegen,
    };

    #[test]
    #[inline]
    fn an_equity_goes_into_json_as_its_shortest_decimal() {
        for (equity, written) in [
            (32.0, "32"),
            (-87.25, "-87.25"),
            (71.303, "71.303"),
            (0.001, "0.001"),
            (0.0, "0"),
            (16384.001, "16384.001"),
            (-2147483.648, "-2147483.648"),
        ] {
            let play = JsonPlayWithEquity {
                equity,
                play: JsonPlay::Exchange {
                    tiles: [][..].into(),
                },
            };
            let json = serde_json::to_string(&play).unwrap();
            assert!(
                json.starts_with(&format!("{{\"equity\":{written},")),
                "{json}"
            );
            assert_eq!(
                serde_json::to_value(&play).unwrap()["equity"].to_string(),
                written
            );
        }
    }

    #[test]
    #[inline]
    fn an_equity_read_from_json_keeps_its_millipoints() {
        for (json, millipoints) in [
            (r#"{"equity":71.303,"action":"exchange","tiles":[]}"#, 71303),
            (
                r#"{"equity":16384.001,"action":"exchange","tiles":[]}"#,
                16384001,
            ),
            (
                r#"{"equity":-2147483.648,"action":"exchange","tiles":[]}"#,
                i32::MIN,
            ),
        ] {
            let play = serde_json::from_str::<JsonPlayWithEquity>(json).unwrap();
            let valued = movegen::ValuedMove::try_from(&play).unwrap();
            assert_eq!(valued.equity, equity::Equity::new(millipoints), "{json}");
        }
        for equity in [
            (f64::from(i32::MAX) + 1.0) / f64::from(equity::SCALE),
            (f64::from(i32::MIN) - 1.0) / f64::from(equity::SCALE),
            f64::INFINITY,
            f64::NAN,
        ] {
            let play = JsonPlayWithEquity {
                equity,
                play: JsonPlay::Exchange {
                    tiles: [][..].into(),
                },
            };
            assert!(movegen::ValuedMove::try_from(&play).is_err(), "{equity}");
        }
    }

    #[test]
    #[inline]
    fn a_play_read_in_place_writes_the_json_its_copy_writes() {
        let plays = [
            movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            movegen::Play::Exchange {
                tiles: [0, 3, 3, 26][..].into(),
            },
            movegen::Play::Place {
                down: true,
                lane: 7,
                idx: 3,
                word: [3, 0, 0x81, 20, 0x9a][..].into(),
                score: equity::Points::new(27).scaled(),
            },
            movegen::Play::Place {
                down: false,
                lane: 0,
                idx: 14,
                word: [1][..].into(),
                score: equity::Equity::ZERO,
            },
        ];
        for play in &plays {
            assert_eq!(
                serde_json::to_string(&<JsonPlayRef<'_>>::from(play)).unwrap(),
                serde_json::to_string(&JsonPlay::from(play)).unwrap()
            );
            for equity in [32.0, -87.25, 71.303, 0.001, 0.0] {
                let valued = movegen::ValuedMove {
                    equity: equity::Equity::new((equity * f64::from(equity::SCALE)).round() as i32),
                    play: play.clone(),
                };
                assert_eq!(
                    serde_json::to_string(&<JsonPlayRefWithEquity<'_>>::from(&valued)).unwrap(),
                    serde_json::to_string(&JsonPlayWithEquity::from(&valued)).unwrap()
                );
            }
        }
    }
}
