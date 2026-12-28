// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    equity, error, game_config, game_state, jumbled_woadwage, kibitzer, kwg, move_filter, movegen,
    woadwage,
};

// why validate_play refuses a move that the rules forbid but a game can hold
pub const TOO_FEW_TO_EXCHANGE: &str = "not enough tiles to allow exchanges";
pub const NO_EXCHANGES_LEFT: &str = "no exchanges left for this player";
pub const TOO_SHORT: &str = "word is too short";
pub const OFF_THE_STAR: &str = "word does not cover starting square";
pub const DETACHED: &str = "word is detached from existing tiles";
pub const RULED_OUT: [&str; 5] = [
    TOO_FEW_TO_EXCHANGE,
    NO_EXCHANGES_LEFT,
    TOO_SHORT,
    OFF_THE_STAR,
    DETACHED,
];

pub struct PlayScorer {
    rack_tally: Vec<u8>,
    word_iter: move_filter::LimitedVocabChecker,
}

// what a search takes of a game's scorer
pub trait Scores: Send + 'static {
    // whether a reply model's endgames go a ply deeper each pass, not each
    // played out at once
    const REPLIES_DEEPEN: bool;

    fn new() -> Self;

    // the rack tile behind a tile a play places or a board holds
    fn held_tile(tile: u8) -> u8;

    // the number json gives a tile a play places or a board holds, and the
    // tile of a number
    #[inline(always)]
    fn number_of(tile: u8) -> i8 {
        kibitzer::signed_tile(tile)
    }

    #[inline(always)]
    fn tile_of(number: i8) -> u8 {
        kibitzer::placed_tile(number)
    }

    // as PlayScorer::validate_play
    fn validate_play<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
    ) -> error::Returns<Option<movegen::Play>>;

    fn words_are_valid<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> bool;

    fn compute_score<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> i32;

    fn compute_equity<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
        leave_scale: i32,
        recounted_score: i32,
    ) -> error::Returns<i32>;

    // with an empty bag, the points a player loses by keeping tiles that make
    // these
    fn kept_penalty(points: i32) -> i32;

    // the same by passing, which keeps the whole rack
    #[inline(always)]
    fn pass_penalty(points: i32) -> i32 {
        Self::kept_penalty(points)
    }
}

impl Scores for PlayScorer {
    const REPLIES_DEEPEN: bool = false;

    #[inline(always)]
    fn new() -> Self {
        Self::new()
    }

    #[inline(always)]
    fn held_tile(tile: u8) -> u8 {
        tile & !((tile as i8) >> 7) as u8
    }

    #[inline(always)]
    fn validate_play<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
    ) -> error::Returns<Option<movegen::Play>> {
        self.validate_play(board_snapshot, game_state, play)
    }

    #[inline(always)]
    fn words_are_valid<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> bool {
        self.words_are_valid(board_snapshot, play)
    }

    #[inline(always)]
    fn compute_score<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> i32 {
        self.compute_score(board_snapshot, play)
    }

    #[inline(always)]
    fn compute_equity<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
        leave_scale: i32,
        recounted_score: i32,
    ) -> error::Returns<i32> {
        self.compute_equity(
            board_snapshot,
            game_state,
            play,
            leave_scale,
            recounted_score,
        )
    }

    #[inline(always)]
    fn kept_penalty(points: i32) -> i32 {
        10 + 2 * points
    }
}

// a play scored without being played (PlayScorer::score_play): refused, with
// why it is no play on the board for the rack; or whether it was written as
// the scorer writes it (an exchange's tiles in tile order, a play of one tile
// along the way it makes a word), the play as the scorer writes it, its score
// counted again, and its static equity, in thousandths of a point
pub enum ScoredPlay {
    Refused(error::BoxAnyError),
    Scored {
        canonical: bool,
        play: movegen::Play,
        equity: i32,
    },
}

impl PlayScorer {
    pub fn new() -> Self {
        Self {
            rack_tally: Vec::new(),
            word_iter: move_filter::LimitedVocabChecker::new(),
        }
    }

    // Does not validate rack, may crash if invalid tile.
    #[inline(always)]
    fn set_rack_tally(&mut self, game_config: &game_config::GameConfig, rack: &[u8]) {
        self.rack_tally.clear();
        self.rack_tally
            .resize(game_config.alphabet().len() as usize, 0);
        rack.iter()
            .for_each(|&tile| self.rack_tally[tile as usize] += 1);
    }

    // Ok(None) if valid and canonical.
    // Ok(Some(canonical_play)) if valid but not canonical.
    // Err(reason) if invalid.
    #[inline(always)]
    pub fn validate_play<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
    ) -> error::Returns<Option<movegen::Play>> {
        let game_config = board_snapshot.game_config;

        match play {
            movegen::Play::Exchange { tiles } => {
                if tiles.is_empty() {
                    return Ok(None);
                } else if !game_config.bag_allows_exchange(game_state.bag.len()) {
                    return Err(TOO_FEW_TO_EXCHANGE.into());
                } else if tiles.len() > game_state.bag.len() {
                    // the tiles thrown back are drawn for first, so the bag
                    // must hold as many (the generator offers no more)
                    return_error!("cannot exchange more tiles than the bag holds".into());
                } else if game_state.current_player().num_exchanges
                    >= game_config.exchanges_allowed_per_player()
                {
                    return Err(NO_EXCHANGES_LEFT.into());
                }

                let alphabet = game_config.alphabet();
                let alphabet_len_without_blank = alphabet.len() - 1;
                if !tiles.iter().all(|&tile| tile <= alphabet_len_without_blank) {
                    return_error!("exchanged tile not in alphabet".into());
                }

                self.set_rack_tally(game_config, &game_state.current_player().rack);
                let can_consummate_tiles = tiles.iter().all(|&tile| {
                    if self.rack_tally[tile as usize] > 0 {
                        self.rack_tally[tile as usize] -= 1;
                        true
                    } else {
                        false
                    }
                });
                if !can_consummate_tiles {
                    return_error!("cannot exchange a tile not on rack".into());
                }

                if tiles
                    .iter()
                    .zip(&tiles[1..])
                    .all(|(&tile0, &tile1)| tile0 <= tile1)
                {
                    Ok(None)
                } else {
                    let mut sorted_tiles = tiles.to_vec();
                    sorted_tiles.sort_unstable();
                    Ok(Some(movegen::Play::Exchange {
                        tiles: sorted_tiles[..].into(),
                    }))
                }
            }
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } => {
                let word_len = word.len();

                let (row, col) = if *down { (*idx, *lane) } else { (*lane, *idx) };
                let board_layout = game_config.board_layout();
                let dim = board_layout.dim();
                if row < 0 || col < 0 || row >= dim.rows || col >= dim.cols {
                    return_error!("invalid coordinates".into());
                }

                let strider = dim.lane(*down, *lane);
                let end_idx_exclusive = *idx as usize + word_len;
                if end_idx_exclusive > strider.len() as usize {
                    return_error!("word extends out of board".into());
                }

                if (*idx > 0 && board_snapshot.board_tiles[strider.at_in_lane(idx - 1)] != 0)
                    || (end_idx_exclusive < strider.len() as usize
                        && board_snapshot.board_tiles[strider.at_in_lane(end_idx_exclusive as i8)]
                            != 0)
                {
                    return_error!("word is not whole word".into());
                }

                let mut num_played = 0;
                let mut attaches_to_existing_tile = false;
                let mut transpose_idx = None;
                let alphabet = game_config.alphabet();
                let alphabet_len_without_blank = alphabet.len() - 1;
                self.set_rack_tally(game_config, &game_state.current_player().rack);
                let premiums = board_layout.premiums();
                for (&tile, i) in word.iter().zip(*idx..) {
                    let strider_at_i = strider.at_in_lane(i);
                    let board_tile = board_snapshot.board_tiles[strider_at_i];
                    if tile != 0 {
                        if board_tile != 0 {
                            return_error!("cannot place a tile onto an occupied square".into());
                        }
                        let premium = &premiums[strider_at_i];
                        if premium.word_multiplier == 0 && premium.tile_multiplier == 0 {
                            return_error!("cannot place a tile onto a punctured square".into());
                        }
                        if tile & 0x7f > alphabet_len_without_blank || tile == 0x80 {
                            return_error!("placed tile not in alphabet".into());
                        }
                        let placed_tile = tile & !((tile as i8) >> 7) as u8;
                        if self.rack_tally[placed_tile as usize] > 0 {
                            self.rack_tally[placed_tile as usize] -= 1;
                        } else {
                            return_error!("cannot place a tile not on rack".into());
                        }
                        let may_transpose = *down && num_played == 0;
                        num_played += 1;
                        if !attaches_to_existing_tile || may_transpose {
                            let perpendicular_strider = dim.lane(!*down, i);
                            if (*lane > 0
                                && board_snapshot.board_tiles
                                    [perpendicular_strider.at_in_lane(*lane - 1)]
                                    != 0)
                                || (*lane + 1 < perpendicular_strider.len()
                                    && board_snapshot.board_tiles
                                        [perpendicular_strider.at_in_lane(*lane + 1)]
                                        != 0)
                            {
                                if may_transpose {
                                    transpose_idx = Some(i);
                                }
                                attaches_to_existing_tile = true;
                            }
                        }
                    } else {
                        if board_tile == 0 {
                            return_error!("cannot place nothing onto an empty square".into());
                        }
                        attaches_to_existing_tile = true;
                    }
                }
                if num_played == 0 {
                    return_error!("word does not place a new tile".into());
                }
                // the rules' own checks follow, after every check of what a
                // board can hold, so a move failing only these is one a game
                // can still show
                if word_len < 2 {
                    return Err(TOO_SHORT.into());
                }

                if !game_state.board_tiles.iter().any(|&tile| tile != 0) {
                    if !if *down {
                        *lane == board_layout.star_col() && {
                            let star_idx = board_layout.star_row();
                            *idx <= star_idx && star_idx < end_idx_exclusive as i8
                        }
                    } else {
                        *lane == board_layout.star_row() && {
                            let star_idx = board_layout.star_col();
                            *idx <= star_idx && star_idx < end_idx_exclusive as i8
                        }
                    } {
                        return Err(OFF_THE_STAR.into());
                    }
                } else if !attaches_to_existing_tile {
                    return Err(DETACHED.into());
                }

                if num_played == 1
                    && let Some(i) = transpose_idx
                {
                    // force single-tile plays to be in preferred direction
                    let perpendicular_strider = dim.lane(!*down, i);
                    let mut j = *lane;
                    while j > 0
                        && board_snapshot.board_tiles[perpendicular_strider.at_in_lane(j - 1)] != 0
                    {
                        j -= 1;
                    }
                    let perpendicular_strider_len = perpendicular_strider.len();
                    let mut k = *lane + 1;
                    while k < perpendicular_strider_len
                        && board_snapshot.board_tiles[perpendicular_strider.at_in_lane(k)] != 0
                    {
                        k += 1;
                    }
                    let mut transposed_word = vec![0u8; (k - j) as usize];
                    transposed_word[(*lane - j) as usize] = word[(i - *idx) as usize];
                    return Ok(Some(movegen::Play::Place {
                        down: !*down,
                        lane: i,
                        idx: j,
                        word: transposed_word[..].into(),
                        score: *score,
                    }));
                }

                Ok(None)
            }
        }
    }

    #[inline(always)]
    pub fn words_all<Callback: FnMut(&[u8]) -> bool, N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
        cb: Callback,
    ) -> bool {
        match &play {
            movegen::Play::Exchange { .. } => true,
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            } => self.word_iter.words_placed_are_ok(
                board_snapshot,
                *down,
                *lane,
                *idx,
                &word[..],
                cb,
            ),
        }
    }

    #[inline(always)]
    fn classic_words_checker<'a, N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &'a movegen::BoardSnapshot<'_, N, L>,
    ) -> impl FnMut(&[u8]) -> bool + 'a + use<'a, N, L> {
        move |word: &[u8]| {
            let mut p = 0;
            for &tile in word {
                p = board_snapshot.vocab.words().seek(p, tile);
                if p <= 0 {
                    return false;
                }
            }
            board_snapshot.vocab.words().node_in_run(p).accepts()
        }
    }

    #[inline(always)]
    fn woadwage_words_checker<'a, N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &'a movegen::BoardSnapshot<'_, N, L>,
    ) -> impl FnMut(&[u8]) -> bool + 'a + use<'a, N, L> {
        move |word: &[u8]| woadwage::accepts(board_snapshot.vocab.words(), word)
    }

    #[inline(always)]
    fn jumbled_woadwage_words_checker<'a, N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &'a movegen::BoardSnapshot<'_, N, L>,
    ) -> impl FnMut(&[u8]) -> bool + 'a + use<'a, N, L> {
        move |word: &[u8]| jumbled_woadwage::accepts(board_snapshot.vocab.words(), word)
    }

    #[inline(always)]
    fn jumbled_words_checker<'a, N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &'a movegen::BoardSnapshot<'_, N, L>,
    ) -> impl FnMut(&[u8]) -> bool + 'a + use<'a, N, L> {
        move |word: &[u8]| {
            // doing this the slow way, with no additional space
            let mut p = 0;
            let mut current_min_tile = word.iter().min();
            while let Some(&current_tile) = current_min_tile {
                for &tile in word {
                    if tile == current_tile {
                        p = board_snapshot.vocab.words().seek(p, tile);
                        if p <= 0 {
                            return false;
                        }
                    }
                }
                current_min_tile = word.iter().filter(|&&tile| tile > current_tile).min();
            }
            board_snapshot.vocab.words().node_in_run(p).accepts()
        }
    }

    #[inline(always)]
    pub fn words_are_valid<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> bool {
        match board_snapshot.game_config.game_rules() {
            game_config::GameRules::Classic => {
                let checker = self.classic_words_checker(board_snapshot);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::Woadwage => {
                let checker = self.woadwage_words_checker(board_snapshot);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::JumbledWoadwage => {
                let checker = self.jumbled_woadwage_words_checker(board_snapshot);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::Jumbled => {
                let checker = self.jumbled_words_checker(board_snapshot);
                self.words_all(board_snapshot, play, checker)
            }
        }
    }

    #[inline(always)]
    fn collect_words<'a>(
        &mut self,
        mut checker: impl FnMut(&[u8]) -> bool + 'a,
        mut save_word: impl FnMut(&[u8], bool) + 'a,
    ) -> impl FnMut(&[u8]) -> bool + 'a {
        move |word: &[u8]| {
            save_word(word, checker(word));
            true // always continue iterating
        }
    }

    // every word the play forms, in the order it forms them (its own word
    // first, then each word across it), each with whether the lexicon has it
    #[inline(always)]
    pub fn find_words<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
        save_word: impl FnMut(&[u8], bool),
    ) {
        match board_snapshot.game_config.game_rules() {
            game_config::GameRules::Classic => {
                let checker = self.classic_words_checker(board_snapshot);
                let checker = self.collect_words(checker, save_word);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::Woadwage => {
                let checker = self.woadwage_words_checker(board_snapshot);
                let checker = self.collect_words(checker, save_word);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::JumbledWoadwage => {
                let checker = self.jumbled_woadwage_words_checker(board_snapshot);
                let checker = self.collect_words(checker, save_word);
                self.words_all(board_snapshot, play, checker)
            }
            game_config::GameRules::Jumbled => {
                let checker = self.jumbled_words_checker(board_snapshot);
                let checker = self.collect_words(checker, save_word);
                self.words_all(board_snapshot, play, checker)
            }
        };
    }

    #[inline(always)]
    pub fn find_invalid_words<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
        mut save_invalid_word: impl FnMut(&[u8]),
    ) {
        self.find_words(board_snapshot, play, |word, valid| {
            if !valid {
                save_invalid_word(word);
            }
        });
    }

    // Unused &mut self for future-proofing.
    // Assume play is valid.
    #[inline(always)]
    pub fn compute_score<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> i32 {
        let game_config = board_snapshot.game_config;

        let mut recounted_score = 0;
        match &play {
            movegen::Play::Exchange { .. } => {}
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            } => {
                let alphabet = game_config.alphabet();
                let board_layout = game_config.board_layout();
                let premiums = board_layout.premiums();
                let dim = board_layout.dim();
                let strider = dim.lane(*down, *lane);
                let mut num_played = 0;

                {
                    let mut word_multiplier = 1;
                    let mut word_score = 0i32;
                    for (&tile, i) in word.iter().zip(*idx..) {
                        let strider_at_i = strider.at_in_lane(i);
                        let tile_multiplier;
                        let premium = &premiums[strider_at_i];
                        let placed_tile = if tile != 0 {
                            num_played += 1;
                            word_multiplier *= i32::from(premium.word_multiplier);
                            tile_multiplier = premium.tile_multiplier;
                            tile
                        } else {
                            tile_multiplier = 1;
                            board_snapshot.board_tiles[strider_at_i]
                        };
                        let face_value_tile_score = alphabet.scaled_score(placed_tile).raw();
                        let tile_score = face_value_tile_score * i32::from(tile_multiplier);
                        word_score += tile_score;
                    }
                    let multiplied_word_score = word_score * word_multiplier;
                    recounted_score += multiplied_word_score;
                }

                for (&tile, i) in word.iter().zip(*idx..) {
                    if tile != 0 {
                        let perpendicular_strider = dim.lane(!*down, i);
                        let mut j = *lane;
                        while j > 0
                            && board_snapshot.board_tiles[perpendicular_strider.at_in_lane(j - 1)]
                                != 0
                        {
                            j -= 1;
                        }
                        let perpendicular_strider_len = perpendicular_strider.len();
                        if j == *lane
                            && if j + 1 < perpendicular_strider_len {
                                board_snapshot.board_tiles[perpendicular_strider.at_in_lane(j + 1)]
                                    == 0
                            } else {
                                true
                            }
                        {
                            continue;
                        }
                        let mut word_multiplier = 1;
                        let mut word_score = 0i32;
                        for j in j..perpendicular_strider_len {
                            let perpendicular_strider_at_j = perpendicular_strider.at_in_lane(j);
                            let tile_multiplier;
                            let premium = &premiums[perpendicular_strider_at_j];
                            let placed_tile = if j == *lane {
                                word_multiplier *= i32::from(premium.word_multiplier);
                                tile_multiplier = premium.tile_multiplier;
                                tile
                            } else {
                                tile_multiplier = 1;
                                board_snapshot.board_tiles[perpendicular_strider_at_j]
                            };
                            if placed_tile == 0 {
                                break;
                            }
                            let face_value_tile_score = alphabet.scaled_score(placed_tile).raw();
                            let tile_score = face_value_tile_score * i32::from(tile_multiplier);
                            word_score += tile_score;
                        }
                        let multiplied_word_score = word_score * word_multiplier;
                        recounted_score += multiplied_word_score;
                    }
                }
                // playing more tiles than a rack holds (from an overdrawn
                // rack) earns a full rack's bonus
                let num_played_bonus =
                    game_config.num_played_bonus(num_played.min(game_config.rack_size()));
                recounted_score += i32::from(num_played_bonus) * equity::SCALE;
            }
        };

        recounted_score
    }

    // Assume recounted_score came from compute_score().
    #[inline(always)]
    pub fn compute_equity<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
        leave_scale: i32,
        recounted_score: i32,
    ) -> error::Returns<i32> {
        let game_config = board_snapshot.game_config;

        self.set_rack_tally(game_config, &game_state.current_player().rack);
        match play {
            movegen::Play::Exchange { tiles } => {
                tiles
                    .iter()
                    .for_each(|&tile| self.rack_tally[tile as usize] -= 1);
            }
            movegen::Play::Place { word, .. } => {
                word.iter().for_each(|&tile| {
                    if tile & 0x80 != 0 {
                        self.rack_tally[0] -= 1;
                    } else if tile != 0 {
                        self.rack_tally[tile as usize] -= 1;
                    }
                });
            }
        };

        let mut recounted_equity = recounted_score;
        if game_state.bag.is_empty() {
            // empty bag, do not add leave.
            if self.rack_tally.iter().any(|&count| count != 0) {
                let kept_tiles_worth = (0u8..)
                    .zip(self.rack_tally.iter())
                    .map(|(tile, &count)| {
                        i32::from(count) * i32::from(game_config.alphabet().score(tile))
                    })
                    .sum::<i32>();
                let kept_tiles_penalty = Self::kept_penalty(kept_tiles_worth);
                recounted_equity -= kept_tiles_penalty * equity::SCALE;
            } else {
                let mut unplayed_tiles_worth = 0;
                for (player, player_idx) in game_state.players.iter().zip(0u8..) {
                    if player_idx != game_state.turn {
                        let their_tile_worth = player
                            .rack
                            .iter()
                            .map(|&tile| i32::from(game_config.alphabet().score(tile)))
                            .sum::<i32>();
                        unplayed_tiles_worth += their_tile_worth;
                    }
                }
                let unplayed_tiles_bonus = 2 * unplayed_tiles_worth;
                recounted_equity += unplayed_tiles_bonus * equity::SCALE;
            }
        } else {
            let leave_value = board_snapshot
                .klv
                .leave_value_from_tally(&self.rack_tally)
                .raw();
            let adjusted = i32::try_from(
                i64::from(leave_value) * i64::from(leave_scale)
                    / i64::from(move_filter::LEAVE_SCALE_DENOM),
            )?;
            recounted_equity = recounted_equity
                .checked_add(adjusted)
                .ok_or("score plus adjusted leave is out of range")?;
            if !game_state.board_tiles.iter().any(|&tile| tile != 0) {
                match play {
                    movegen::Play::Exchange { .. } => {}
                    movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        ..
                    } => {
                        let alphabet = game_config.alphabet();
                        let board_layout = game_config.board_layout();
                        let premiums = board_layout.premiums();
                        let dim = board_layout.dim();
                        // check board_layout's danger_star precomputation
                        let num_lanes = if *down { dim.cols } else { dim.rows };
                        let strider1 = if *lane > 0 {
                            Some(dim.lane(*down, *lane - 1))
                        } else {
                            None
                        };
                        let strider2 = if *lane < num_lanes - 1 {
                            Some(dim.lane(*down, *lane + 1))
                        } else {
                            None
                        };
                        let dangerous_vowel_count = (word.iter().zip(*idx..))
                            .filter(|&(&tile, ref i)| {
                                tile != 0 && alphabet.is_vowel(tile) && {
                                    (match strider1 {
                                        Some(ref strider) => {
                                            let premium = &premiums[strider.at_in_lane(*i)];
                                            premium.tile_multiplier != 1
                                                || premium.word_multiplier != 1
                                        }
                                        None => false,
                                    }) || (match strider2 {
                                        Some(ref strider) => {
                                            let premium = &premiums[strider.at_in_lane(*i)];
                                            premium.tile_multiplier != 1
                                                || premium.word_multiplier != 1
                                        }
                                        None => false,
                                    })
                                }
                            })
                            .count();
                        let dangerous_vowel_penalty =
                            dangerous_vowel_count as i32 * equity::OPENING_HOTSPOT_PENALTY;
                        recounted_equity -= dangerous_vowel_penalty;
                    }
                }
            }
        }

        Ok(recounted_equity)
    }

    // play checked against the board, the side to move's rack, and the bag
    // (validate_play), its score counted again (compute_score), and its static
    // equity (compute_equity), without playing it; the words it makes that the
    // lexicon lacks go in invalid, one after another, each ending where ends
    // says
    #[inline]
    pub fn score_play<N: kwg::Node, L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: movegen::Play,
        (invalid, ends): (&mut Vec<u8>, &mut Vec<usize>),
    ) -> error::Returns<ScoredPlay> {
        let adjusted = match self.validate_play(board_snapshot, game_state, &play) {
            Ok(adjusted) => adjusted,
            Err(e) => return Ok(ScoredPlay::Refused(e)),
        };
        let canonical = adjusted.is_none();
        let mut play = adjusted.unwrap_or(play);
        let score = self.compute_score(board_snapshot, &play);
        if let movegen::Play::Place { score: counted, .. } = &mut play {
            *counted = equity::Equity::new(score);
        }
        let equity = self.compute_equity(
            board_snapshot,
            game_state,
            &play,
            move_filter::LEAVE_SCALE_DENOM,
            score,
        )?;
        invalid.clear();
        ends.clear();
        self.find_invalid_words(board_snapshot, &play, |word| {
            invalid.extend_from_slice(word);
            ends.push(invalid.len());
        });
        Ok(ScoredPlay::Scored {
            canonical,
            play,
            equity,
        })
    }
}

impl Default for PlayScorer {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
pub fn score_and_blank_deltas<N: kwg::Node, L: kwg::Node>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    down: bool,
    lane: i8,
    idx: i8,
    word: &[u8],
    out: &mut Vec<(u8, i32)>,
) -> i32 {
    let game_config = board_snapshot.game_config;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let premiums = board_layout.premiums();
    let dim = board_layout.dim();
    let strider = dim.lane(down, lane);
    let blank_scaled = alphabet.scaled_score(0).raw();
    out.clear();

    let mut recounted_score = 0;
    let mut num_played = 0;

    {
        let mut word_multiplier = 1;
        let mut word_score = 0i32;
        for (&tile, i) in word.iter().zip(idx..) {
            let strider_at_i = strider.at_in_lane(i);
            let tile_multiplier;
            let premium = &premiums[strider_at_i];
            let placed_tile = if tile != 0 {
                num_played += 1;
                word_multiplier *= i32::from(premium.word_multiplier);
                tile_multiplier = premium.tile_multiplier;

                let letter = tile & 0x7f;
                out.push((
                    letter,
                    (alphabet.scaled_score(letter).raw() - blank_scaled)
                        * i32::from(tile_multiplier),
                ));
                letter
            } else {
                tile_multiplier = 1;
                board_snapshot.board_tiles[strider_at_i]
            };
            let face_value_tile_score = alphabet.scaled_score(placed_tile).raw();
            word_score += face_value_tile_score * i32::from(tile_multiplier);
        }
        recounted_score += word_score * word_multiplier;

        for e in out.iter_mut() {
            e.1 *= word_multiplier;
        }
    }

    let mut k = 0;
    for (&tile, i) in word.iter().zip(idx..) {
        if tile != 0 {
            let letter = tile & 0x7f;
            let perpendicular_strider = dim.lane(!down, i);
            let mut j = lane;
            while j > 0 && board_snapshot.board_tiles[perpendicular_strider.at_in_lane(j - 1)] != 0
            {
                j -= 1;
            }
            let perpendicular_strider_len = perpendicular_strider.len();
            if j == lane
                && if j + 1 < perpendicular_strider_len {
                    board_snapshot.board_tiles[perpendicular_strider.at_in_lane(j + 1)] == 0
                } else {
                    true
                }
            {
                k += 1;
                continue;
            }
            let mut word_multiplier = 1;
            let mut word_score = 0i32;

            let mut placed_tile_multiplier = 1i32;
            for j in j..perpendicular_strider_len {
                let perpendicular_strider_at_j = perpendicular_strider.at_in_lane(j);
                let tile_multiplier;
                let premium = &premiums[perpendicular_strider_at_j];
                let placed_tile = if j == lane {
                    word_multiplier *= i32::from(premium.word_multiplier);
                    tile_multiplier = premium.tile_multiplier;
                    placed_tile_multiplier = i32::from(premium.tile_multiplier);
                    letter
                } else {
                    tile_multiplier = 1;
                    board_snapshot.board_tiles[perpendicular_strider_at_j]
                };
                if placed_tile == 0 {
                    break;
                }
                let face_value_tile_score = alphabet.scaled_score(placed_tile).raw();
                word_score += face_value_tile_score * i32::from(tile_multiplier);
            }
            recounted_score += word_score * word_multiplier;
            out[k].1 += (alphabet.scaled_score(letter).raw() - blank_scaled)
                * placed_tile_multiplier
                * word_multiplier;
            k += 1;
        }
    }

    let num_played_bonus = game_config.num_played_bonus(num_played);
    recounted_score += i32::from(num_played_bonus) * equity::SCALE;

    recounted_score
}

// for each square a play along a lane could place a tile on, the word
// multiplier its cross word would have (0 where it has none), and the face
// value of the tiles that word would join: the squares of across plays, then
// those of down plays
#[inline]
pub fn fill_cross_words<N: kwg::Node, L: kwg::Node>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    cross: &mut Vec<(u8, i32)>,
) {
    let game_config = board_snapshot.game_config;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let premiums = board_layout.premiums();
    let dim = board_layout.dim();
    let board_tiles = board_snapshot.board_tiles;
    let num_squares = board_tiles.len();
    cross.clear();
    cross.resize(2 * num_squares, (0, 0));
    for down in [false, true] {
        let num_lanes = if down { dim.cols } else { dim.rows };
        for lane in 0..num_lanes {
            let strider = dim.lane(down, lane);
            for i in 0..strider.len() {
                let square = strider.at_in_lane(i);
                if board_tiles[square] != 0 {
                    continue;
                }
                let perpendicular_strider = dim.lane(!down, i);
                let len = perpendicular_strider.len();
                let mut from = lane;
                while from > 0 && board_tiles[perpendicular_strider.at_in_lane(from - 1)] != 0 {
                    from -= 1;
                }
                let mut to = lane + 1;
                while to < len && board_tiles[perpendicular_strider.at_in_lane(to)] != 0 {
                    to += 1;
                }
                if to == lane + 1 && from == lane {
                    continue;
                }
                let mut face = 0i32;
                for j in from..to {
                    if j != lane {
                        face += alphabet
                            .scaled_score(board_tiles[perpendicular_strider.at_in_lane(j)])
                            .raw();
                    }
                }
                cross[usize::from(down) * num_squares + square] =
                    (premiums[square].word_multiplier as u8, face);
            }
        }
    }
}

// score_and_blank_deltas with the cross words read from fill_cross_words'
// entries in place of found on the board; the deltas go to placed, which holds
// at least a tile for each of word's, and the second is how many tiles word
// places
#[inline(always)]
pub fn score_and_blank_deltas_crossed<N: kwg::Node, L: kwg::Node>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    cross: &[(u8, i32)],
    down: bool,
    lane: i8,
    idx: i8,
    word: &[u8],
    placed: &mut [(u8, i32)],
) -> (i32, usize) {
    let game_config = board_snapshot.game_config;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let premiums = board_layout.premiums();
    let dim = board_layout.dim();
    let strider = dim.lane(down, lane);
    let blank_scaled = alphabet.scaled_score(0).raw();
    let cross = &cross[usize::from(down) * board_snapshot.board_tiles.len()..];

    let mut word_multiplier = 1;
    for (&tile, i) in word.iter().zip(idx..) {
        if tile != 0 {
            word_multiplier *= i32::from(premiums[strider.at_in_lane(i)].word_multiplier);
        }
    }

    let mut recounted_score = 0;
    let mut word_score = 0i32;
    let mut num_played = 0;
    for (&tile, i) in word.iter().zip(idx..) {
        let square = strider.at_in_lane(i);
        if tile != 0 {
            let premium = &premiums[square];
            let tile_multiplier = i32::from(premium.tile_multiplier);
            let (cross_multiplier, cross_face) = cross[square];
            let cross_multiplier = i32::from(cross_multiplier);
            let letter = tile & 0x7f;
            let face_value = alphabet.scaled_score(letter).raw();
            word_score += face_value * tile_multiplier;
            recounted_score += (cross_face + face_value * tile_multiplier) * cross_multiplier;
            placed[num_played] = (
                letter,
                (face_value - blank_scaled)
                    * tile_multiplier
                    * (word_multiplier + cross_multiplier),
            );
            num_played += 1;
        } else {
            word_score += alphabet
                .scaled_score(board_snapshot.board_tiles[square])
                .raw();
        }
    }
    recounted_score += word_score * word_multiplier;

    let num_played_bonus = game_config.num_played_bonus(num_played as u8);
    recounted_score += i32::from(num_played_bonus) * equity::SCALE;

    (recounted_score, num_played)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, board_layout, build, klv, matrix};
    use std::collections::BTreeSet;

    #[test]
    #[inline]
    fn an_exchange_past_the_bag_or_the_players_exchanges_is_refused() {
        // exchanges allowed with one tile in the bag: an exchange of no more
        // tiles than the bag holds is taken, one of more is refused (its draw
        // comes before the tiles thrown back go in); with one exchange a
        // player, a second is refused, as the generator offers none
        let mut game_config = game_config::make_exchange_test_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.bag.set_from_iter([5u8, 9]);
        game_state.players[0].rack = vec![1, 2, 3, 4, 5, 6, 7];
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let exchange = |tiles: &[u8]| movegen::Play::Exchange {
            tiles: tiles.into(),
        };
        let mut play_scorer = PlayScorer::new();
        let mut validated = |game_config: &game_config::GameConfig,
                             game_state: &game_state::GameState,
                             tiles: &[u8]| {
            let board_snapshot = movegen::BoardSnapshot::new(
                &game_state.board_tiles,
                game_config,
                &vocab_view,
                &klv,
            );
            play_scorer
                .validate_play(&board_snapshot, game_state, &exchange(tiles))
                .map_err(|e| e.to_string())
        };
        assert!(validated(&game_config, &game_state, &[1, 2]).is_ok());
        assert_eq!(
            validated(&game_config, &game_state, &[1, 2, 3])
                .err()
                .unwrap(),
            "cannot exchange more tiles than the bag holds"
        );
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.exchanges_allowed_per_player = 1;
        assert!(validated(&game_config, &game_state, &[1]).is_ok());
        game_state.players[0].num_exchanges = 1;
        assert_eq!(
            validated(&game_config, &game_state, &[1]).err().unwrap(),
            "no exchanges left for this player"
        );
        // a pass is no exchange
        assert!(validated(&game_config, &game_state, &[]).is_ok());
    }

    #[test]
    #[inline]
    fn a_tile_onto_a_punctured_square_is_refused() {
        let game_config = game_config::make_punctured_english_game_config();
        let words: [bites::Bites; 1] = [[1u8, 20][..].into()];
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.players[0].rack = vec![1, 20];
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let at = |idx: i8| movegen::Play::Place {
            down: false,
            lane: 7,
            idx,
            word: [1, 20][..].into(),
            score: equity::Equity::ZERO,
        };
        let mut play_scorer = PlayScorer::new();
        // F8 is a hole on this board; G8 and H8 take the star
        assert_eq!(
            play_scorer
                .validate_play(&board_snapshot, &game_state, &at(4))
                .err()
                .unwrap()
                .to_string(),
            "cannot place a tile onto a punctured square"
        );
        assert!(
            play_scorer
                .validate_play(&board_snapshot, &game_state, &at(6))
                .is_ok()
        );
    }

    #[test]
    #[inline]
    fn a_jumbled_woadwage_play_takes_a_jumble_or_two_joined_in_every_word_it_forms() {
        let words = [vec![4u8, 1], vec![2, 3], vec![4, 1, 2, 3]];
        let explicit = jumbled_woadwage::tests::explicit_variant(&words);
        let kad = std::sync::Arc::new(jumbled_woadwage::tests::kad_for(&words));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let premiums = vec![
            board_layout::Premium {
                word_multiplier: 1,
                tile_multiplier: 1,
            };
            49
        ];
        let game_config =
            game_config::make_board_test_game_config(board_layout::make_test_board_layout(
                premiums.into_boxed_slice(),
                matrix::Dim { rows: 7, cols: 7 },
                3,
                3,
            ))
            .jumbled_woadwage();
        let mut board_tiles = vec![0u8; 49];
        board_tiles[2 * 7 + 3] = 4;
        board_tiles[4 * 7 + 3] = 2;
        let vocab_view = crate::movegen::Vocab::bare(&kad).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let mut play_scorer = PlayScorer::new();
        let mut cases = 0;
        let mut valid = 0;
        let mut strings = vec![Vec::new()];
        for _ in 0..5 {
            strings = strings
                .iter()
                .flat_map(|s: &Vec<u8>| (1..=4).map(move |t| [s.as_slice(), &[t]].concat()))
                .collect();
            for word in &strings {
                if word.len() >= 2 {
                    let play = movegen::Play::Place {
                        down: false,
                        lane: 0,
                        idx: 0,
                        word: word[..].into(),
                        score: equity::Equity::ZERO,
                    };
                    let is_valid = play_scorer.words_are_valid(&board_snapshot, &play);
                    assert_eq!(is_valid, explicit.contains(word), "{word:?}");
                    valid += is_valid as usize;
                }
                if word.len() <= 4 {
                    let play = movegen::Play::Place {
                        down: false,
                        lane: 3,
                        idx: 3,
                        word: word[..].into(),
                        score: equity::Equity::ZERO,
                    };
                    let cross = [4, word[0], 2];
                    let mut invalid = Vec::new();
                    play_scorer.find_invalid_words(&board_snapshot, &play, |w: &[u8]| {
                        invalid.push(w.to_vec())
                    });
                    let mut expected = Vec::new();
                    if !explicit.contains(word) {
                        expected.push(word.clone());
                    }
                    if !explicit.contains(&cross[..]) {
                        expected.push(cross.to_vec());
                    }
                    invalid.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(invalid, expected, "{word:?}");
                    assert_eq!(
                        play_scorer.words_are_valid(&board_snapshot, &play),
                        expected.is_empty(),
                        "{word:?}"
                    );
                }
                cases += 1;
            }
        }
        assert_eq!(cases, 4 + 16 + 64 + 256 + 1024);
        assert!(valid > 20, "{valid}");
    }

    #[test]
    #[inline]
    fn a_woadwage_play_takes_a_word_or_two_joined_words_in_every_word_it_forms() {
        let words = [vec![1u8], vec![1, 1], vec![1, 2], vec![2, 3], vec![3, 2, 1]];
        let explicit = words
            .iter()
            .cloned()
            .chain(
                words
                    .iter()
                    .flat_map(|a| words.iter().map(|b| [a.as_slice(), b.as_slice()].concat())),
            )
            .collect::<BTreeSet<_>>();
        let machine_words = words
            .iter()
            .map(|word| bites::Bites::from(word.as_slice()))
            .collect::<Vec<_>>();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &machine_words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let premiums = vec![
            board_layout::Premium {
                word_multiplier: 1,
                tile_multiplier: 1,
            };
            49
        ];
        let game_config =
            game_config::make_board_test_game_config(board_layout::make_test_board_layout(
                premiums.into_boxed_slice(),
                matrix::Dim { rows: 7, cols: 7 },
                3,
                3,
            ))
            .woadwage();
        let mut board_tiles = vec![0u8; 49];
        board_tiles[2 * 7 + 3] = 1;
        board_tiles[4 * 7 + 3] = 2;
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let mut play_scorer = PlayScorer::new();
        let mut cases = 0;
        let mut strings = vec![Vec::new()];
        for _ in 0..5 {
            strings = strings
                .iter()
                .flat_map(|s: &Vec<u8>| (1..=4).map(move |t| [s.as_slice(), &[t]].concat()))
                .collect();
            for word in &strings {
                if word.len() >= 2 {
                    let play = movegen::Play::Place {
                        down: false,
                        lane: 0,
                        idx: 0,
                        word: word[..].into(),
                        score: equity::Equity::ZERO,
                    };
                    assert_eq!(
                        play_scorer.words_are_valid(&board_snapshot, &play),
                        explicit.contains(word),
                        "{word:?}"
                    );
                }
                if word.len() <= 4 {
                    let play = movegen::Play::Place {
                        down: false,
                        lane: 3,
                        idx: 3,
                        word: word[..].into(),
                        score: equity::Equity::ZERO,
                    };
                    let cross = [1, word[0], 2];
                    let mut invalid = Vec::new();
                    play_scorer.find_invalid_words(&board_snapshot, &play, |w: &[u8]| {
                        invalid.push(w.to_vec())
                    });
                    let mut expected = Vec::new();
                    if !explicit.contains(word) {
                        expected.push(word.clone());
                    }
                    if !explicit.contains(&cross[..]) {
                        expected.push(cross.to_vec());
                    }
                    invalid.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(invalid, expected, "{word:?}");
                    assert_eq!(
                        play_scorer.words_are_valid(&board_snapshot, &play),
                        expected.is_empty(),
                        "{word:?}"
                    );
                }
                cases += 1;
            }
        }
        assert_eq!(cases, 4 + 16 + 64 + 256 + 1024);
    }

    // with AT across from 8H, a T on 7J, and only AT, ATE, and TE in the
    // lexicon: an exchange out of tile order is scored as the scorer writes
    // it, as is an E on 8J written down (TE), which makes ATE across; AE down
    // is no word; a tile not on the rack is no play
    #[test]
    fn a_play_is_scored_as_the_scorer_writes_it_without_being_played() {
        const A: u8 = 1;
        const E: u8 = 5;
        const T: u8 = 20;
        let game_config = game_config::make_english_game_config();
        let words: [bites::Bites; 3] = [[A, T][..].into(), [A, T, E][..].into(), [T, E][..].into()];
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.board_tiles[7 * 15 + 7..][..2].copy_from_slice(&[A, T]);
        game_state.board_tiles[6 * 15 + 9] = T;
        game_state.players[0].rack = vec![T, A, E];
        let vocab_view = crate::movegen::Vocab::bare(&kwg);
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let mut play_scorer = PlayScorer::new();
        let (mut invalid, mut ends) = (Vec::new(), Vec::new());
        let mut scored = |play| {
            let scored = play_scorer
                .score_play(
                    &board_snapshot,
                    &game_state,
                    play,
                    (&mut invalid, &mut ends),
                )
                .unwrap();
            match scored {
                ScoredPlay::Refused(e) => Err(e.to_string()),
                ScoredPlay::Scored {
                    canonical, play, ..
                } => Ok((canonical, play, invalid.clone(), ends.clone())),
            }
        };
        let exchange = |tiles: &[u8]| movegen::Play::Exchange {
            tiles: tiles.into(),
        };
        let down = |lane, idx, word: &[u8]| movegen::Play::Place {
            down: true,
            lane,
            idx,
            word: word.into(),
            score: equity::Equity::ZERO,
        };
        let Ok((false, play, invalid_words, _)) = scored(exchange(&[T, A])) else {
            panic!("an exchange out of tile order is scored, written otherwise");
        };
        assert!(play == exchange(&[A, T]) && invalid_words.is_empty());
        let ate = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [0, 0, E][..].into(),
            score: equity::Equity::new(5 * equity::SCALE),
        };
        let Ok((false, play, invalid_words, _)) = scored(down(9, 6, &[0, E])) else {
            panic!("E written down beside AT is scored, written otherwise");
        };
        assert!(play == ate && invalid_words.is_empty());
        let Ok((true, _, invalid_words, ends)) = scored(down(7, 7, &[0, E])) else {
            panic!("AE down is scored as written");
        };
        assert_eq!((invalid_words, ends), (vec![A, E], vec![2]));
        assert_eq!(
            scored(exchange(&[A, A])).err().as_deref(),
            Some("cannot exchange a tile not on rack")
        );
    }
}
