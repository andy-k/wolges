// Copyright (C) 2020-2026 Andy Kurnia.

use super::{bag, equity, error, game_config, movegen, play_scorer};
use rand::prelude::*;

// each tile taken off the rack as swap_remove would, but moved past the rack's
// kept part rather than dropped, so a tile the rack lacks leaves it holding
// every tile it held (their order changed), and only a whole success shortens
// it
#[inline(always)]
pub fn use_tiles<II: IntoIterator<Item = u8>>(
    rack: &mut Vec<u8>,
    tiles_iter: II,
) -> error::Returns<()> {
    let mut kept = rack.len();
    for tile in tiles_iter {
        let pos = rack[..kept]
            .iter()
            .rposition(|&t| t == tile)
            .ok_or("bad tile")?;
        kept -= 1;
        rack.swap(pos, kept);
    }
    rack.truncate(kept);
    Ok(())
}

#[inline(always)]
pub fn lead_over_best_opponent(player: usize, scores: impl Iterator<Item = i64>) -> i64 {
    let (mut mine, mut best) = (0, None);
    for (i, score) in scores.enumerate() {
        if i == player {
            mine = score;
        } else {
            best = best.max(Some(score));
        }
    }
    best.map_or(mine, |best| mine - best)
}

pub struct GamePlayer {
    pub score: equity::Equity,
    pub rack: Vec<u8>,
    pub num_exchanges: i16, // lifetime
}

impl Clone for GamePlayer {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            score: self.score,
            rack: self.rack.clone(),
            num_exchanges: self.num_exchanges,
        }
    }

    #[inline(always)]
    fn clone_from(&mut self, source: &Self) {
        self.score.clone_from(&source.score);
        self.rack.clone_from(&source.rack);
        self.num_exchanges.clone_from(&source.num_exchanges);
    }
}

pub struct GameState {
    pub players: Box<[GamePlayer]>,
    pub board_tiles: Box<[u8]>,
    pub bag: bag::Bag,
    pub turn: u8,
    pub zero_turns: u16,
    pub pass_turns: u16,
}

impl Clone for GameState {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            players: self.players.clone(),
            board_tiles: self.board_tiles.clone(),
            bag: self.bag.clone(),
            turn: self.turn,
            zero_turns: self.zero_turns,
            pass_turns: self.pass_turns,
        }
    }

    #[inline(always)]
    fn clone_from(&mut self, source: &Self) {
        self.players.clone_from(&source.players);
        self.board_tiles.clone_from(&source.board_tiles);
        self.bag.clone_from(&source.bag);
        self.turn.clone_from(&source.turn);
        self.zero_turns.clone_from(&source.zero_turns);
        self.pass_turns.clone_from(&source.pass_turns);
    }
}

// the error of a game whose turns without a score are past what can be counted
#[derive(Debug)]
pub struct NeverEnds;

impl std::fmt::Display for NeverEnds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("too many turns without a score")
    }
}

impl std::error::Error for NeverEnds {}

fn one_more(turns: u16) -> error::Returns<u16> {
    Ok(turns.checked_add(1).ok_or(NeverEnds)?)
}

impl GameState {
    // The other methods must be called with the same game_config.
    pub fn new(game_config: &game_config::GameConfig) -> Self {
        let board_layout = game_config.board_layout();
        let dim = board_layout.dim();
        let rack_size = game_config.rack_size() as usize;
        let alphabet = game_config.alphabet();
        Self {
            players: (0..game_config.num_players())
                .map(|_| GamePlayer {
                    score: equity::Equity::ZERO,
                    rack: Vec::with_capacity(rack_size),
                    num_exchanges: 0,
                })
                .collect(),
            board_tiles: vec![0u8; (dim.rows as usize) * (dim.cols as usize)].into_boxed_slice(),
            bag: bag::Bag::new(alphabet),
            turn: 0,
            zero_turns: 0,
            pass_turns: 0,
        }
    }

    pub fn reset(&mut self) {
        for player in self.players.iter_mut() {
            player.score = equity::Equity::ZERO;
            player.rack.clear();
            player.num_exchanges = 0;
        }
        self.board_tiles.iter_mut().for_each(|m| *m = 0);
        self.bag.reset();
        self.turn = 0;
        self.zero_turns = 0;
        self.pass_turns = 0;
    }

    #[inline(always)]
    pub fn reset_and_draw_tiles<R: Rng + ?Sized>(
        &mut self,
        game_config: &game_config::GameConfig,
        rng: &mut R,
    ) {
        self.reset();
        self.bag.shuffle(rng);
        for player in self.players.iter_mut() {
            self.bag
                .replenish_back(&mut player.rack, game_config.rack_size() as usize);
        }
    }

    #[inline(always)]
    pub fn reset_and_draw_tiles_double_ended<R: Rng + ?Sized>(
        &mut self,
        game_config: &game_config::GameConfig,
        rng: &mut R,
    ) {
        self.reset();
        self.bag.shuffle(rng);
        for (i, player) in self.players.iter_mut().enumerate() {
            self.bag
                .replenish(&mut player.rack, game_config.rack_size() as usize, i);
        }
    }

    // an opponent holding a desired tile not found in bag will draw another.
    // if desired tile is missing, final rack will be shorter.
    #[inline(always)]
    pub fn set_current_rack(&mut self, desired_rack: &[u8]) {
        self.bag
            .return_tiles(&self.players[self.turn as usize].rack);
        self.players[self.turn as usize].rack.clear();
        for &tile in desired_rack {
            match self.bag.remove_tile(tile) {
                Some(()) => {
                    self.players[self.turn as usize].rack.push(tile);
                }
                None => {
                    for i in 0..self.players.len() {
                        if i != self.turn as usize {
                            match self.players[i].rack.iter().rposition(|&t| t == tile) {
                                Some(pos) => {
                                    let len = self.players[i].rack.len();
                                    self.players[i].rack.swap_remove(pos);
                                    self.players[self.turn as usize].rack.push(tile);
                                    self.bag.replenish(&mut self.players[i].rack, len, i);
                                    break;
                                }
                                None => continue,
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn current_player(&self) -> &GamePlayer {
        &self.players[self.turn as usize]
    }

    #[inline(always)]
    pub fn play<R: Rng + ?Sized>(
        &mut self,
        game_config: &game_config::GameConfig,
        rng: &mut R,
        play: &movegen::Play,
    ) -> error::Returns<()> {
        self.play_of::<play_scorer::PlayScorer, R>(game_config, rng, play)
    }

    // the same, of a game whose placed tiles S reads
    #[inline(always)]
    pub fn play_of<S: play_scorer::Scores, R: Rng + ?Sized>(
        &mut self,
        game_config: &game_config::GameConfig,
        rng: &mut R,
        play: &movegen::Play,
    ) -> error::Returns<()> {
        let current_player = &mut self.players[self.turn as usize];
        match play {
            movegen::Play::Exchange { tiles } => {
                if tiles.is_empty() {
                    (self.pass_turns, self.zero_turns) =
                        (one_more(self.pass_turns)?, one_more(self.zero_turns)?);
                } else {
                    let zero_turns = if game_config.exchanges_are_zeros() {
                        one_more(self.zero_turns)?
                    } else {
                        0
                    };
                    use_tiles(&mut current_player.rack, tiles.iter().copied())?;
                    self.bag.replenish(
                        &mut current_player.rack,
                        game_config.rack_size() as usize,
                        self.turn as usize,
                    );
                    self.bag.put_back(rng, tiles);
                    self.pass_turns = 0;
                    current_player.num_exchanges += 1;
                    self.zero_turns = zero_turns;
                }
            }
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } => {
                let dim = game_config.board_layout().dim();
                dim.check_span(*down, *lane, *idx, word.len())?;
                let strider = dim.lane(*down, *lane);

                // every check before any change, so a refused play changes
                // nothing but the rack's order
                let new_score = current_player
                    .score
                    .checked_add(*score)
                    .ok_or("score overflow")?;
                use_tiles(
                    &mut current_player.rack,
                    word.iter().filter_map(|&tile| {
                        if tile != 0 {
                            Some(S::held_tile(tile))
                        } else {
                            None
                        }
                    }),
                )?;
                current_player.score = new_score;

                // place the tiles
                for (&tile, i) in word.iter().zip(*idx..) {
                    if tile != 0 {
                        self.board_tiles[strider.at_in_lane(i)] = tile;
                    }
                }

                self.bag.replenish(
                    &mut current_player.rack,
                    game_config.rack_size() as usize,
                    self.turn as usize,
                );
                self.zero_turns = 0;
                self.pass_turns = 0;
            }
        }
        Ok(())
    }

    // count a move challenged off the board: a scoreless turn, and a pass as
    // well where the config says challenges are passes, else a turn that was
    // not a pass, which ends a run of them
    #[inline(always)]
    pub fn challenged_off(&mut self, game_config: &game_config::GameConfig) {
        if game_config.challenges_are_passes() {
            self.pass_turns = self.pass_turns.saturating_add(1);
        } else {
            self.pass_turns = 0;
        }
        self.zero_turns = self.zero_turns.saturating_add(1);
    }

    #[inline(always)]
    pub fn next_turn(&mut self) -> error::Returns<()> {
        let num_players = u8::try_from(self.players.len())?;
        if self.turn >= num_players {
            crate::return_error!(format!(
                "turn {} is out of range for {num_players} {}",
                self.turn,
                crate::text::plural(&num_players, "player", "players")
            ));
        }
        self.turn = (self.turn + 1) % num_players;
        Ok(())
    }

    // whether turns that scored nothing, or passes, have ended the game
    #[inline(always)]
    pub fn scoreless_turns_ended(&self, game_config: &game_config::GameConfig) -> bool {
        (self.pass_turns > 0
            && game_config.num_passes_to_end() != 0
            && self.pass_turns >= u16::from(game_config.num_passes_to_end()))
            || (self.zero_turns > 0
                && game_config.num_zeros_to_end() != 0
                && self.zero_turns >= u16::from(game_config.num_zeros_to_end())
                && (game_config.zeros_can_end_empty_board()
                    || self.board_tiles.iter().any(|&tile| tile != 0)))
    }

    #[inline(always)]
    pub fn check_game_ended(
        &self,
        game_config: &game_config::GameConfig,
        final_scores: &mut [i32],
    ) -> error::Returns<CheckGameEnded> {
        if self.current_player().rack.is_empty() {
            for (i, player) in self.players.iter().enumerate() {
                final_scores[i] = player.score.raw();
            }
            if going_out_doubles(game_config, self.players.len()) {
                final_scores[self.turn as usize] = (2 * equity::SCALE)
                    .checked_mul(
                        game_config
                            .alphabet()
                            .rack_score(&self.players[(1 - self.turn) as usize].rack)
                            .raw(),
                    )
                    .and_then(|bonus| final_scores[self.turn as usize].checked_add(bonus))
                    .ok_or("score overflow")?;
            } else {
                let mut earned = 0i32;
                for (i, player) in self.players.iter().enumerate() {
                    let this_rack = game_config.alphabet().scaled_rack_score(&player.rack).raw();
                    final_scores[i] = final_scores[i]
                        .checked_sub(this_rack)
                        .ok_or("score overflow")?;
                    earned = earned.checked_add(this_rack).ok_or("score overflow")?;
                }
                final_scores[self.turn as usize] = final_scores[self.turn as usize]
                    .checked_add(earned)
                    .ok_or("score overflow")?;
            }
            Ok(CheckGameEnded::PlayedOut)
        } else if self.scoreless_turns_ended(game_config) {
            for (i, player) in self.players.iter().enumerate() {
                final_scores[i] = player
                    .score
                    .checked_sub(game_config.alphabet().scaled_rack_score(&player.rack))
                    .ok_or("score overflow")?
                    .raw();
            }
            Ok(CheckGameEnded::ZeroScores)
        } else {
            Ok(CheckGameEnded::NotEnded)
        }
    }
}

// the game's rule for going out: with two players and the rules' doubling,
// twice the other's rack to whoever goes out; else each loses its own and
// whoever goes out gains them all
#[inline(always)]
pub fn going_out_doubles(game_config: &game_config::GameConfig, players: usize) -> bool {
    players == 2 && game_config.going_out_doubles()
}

#[derive(Clone)]
pub enum CheckGameEnded {
    NotEnded,
    PlayedOut,
    ZeroScores,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_play_errs_when_the_total_would_overflow() {
        let game_config = crate::game_config::make_english_game_config();
        let mut game_state = GameState::new(&game_config);
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        game_state.players[0].score = crate::equity::Equity::new(i32::MAX - 5);
        game_state.players[0].rack = vec![1];
        let play = crate::movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: (&[1][..]).into(),
            score: crate::equity::Equity::new(10),
        };
        assert!(game_state.play(&game_config, &mut rng, &play).is_err());
    }

    #[test]
    fn going_out_errs_when_the_total_would_overflow() {
        let game_config = crate::game_config::make_english_game_config();
        let mut game_state = GameState::new(&game_config);
        game_state.players[0].score = crate::equity::Equity::new(i32::MAX - 5);
        game_state.players[1].rack = vec![26];
        let mut final_scores = vec![0; 2];
        assert!(
            game_state
                .check_game_ended(&game_config, &mut final_scores)
                .is_err()
        );
    }

    #[test]
    fn the_lead_is_over_the_best_opponent() {
        let lead = |player, scores: &[i64]| lead_over_best_opponent(player, scores.iter().copied());
        assert_eq!(lead(0, &[400, 350]), 50);
        assert_eq!(lead(1, &[400, 350]), -50);
        assert_eq!(lead(0, &[400, 350, 380]), 20);
        assert_eq!(lead(0, &[400, 450, 380]), -50);
        assert_eq!(lead(2, &[400, 450, 380]), -70);
        assert_eq!(lead(0, &[400]), 400);
    }

    // two players, one gone out: by the doubling rule it gains twice the
    // other's rack, which the other keeps; by plus/minus (french, as the
    // French federation plays it) it gains the other's rack once and the other
    // loses it. The spread is the same either way
    #[test]
    fn going_out_doubles_or_counts_the_rack_once_each_way() {
        let english = game_config::make_english_game_config();
        let french = game_config::make_french_game_config();
        assert!(english.going_out_doubles() && !french.going_out_doubles());
        let finals = |game_config: &game_config::GameConfig| {
            let mut game_state = GameState::new(game_config);
            game_state.players[0].score = equity::Equity::new(300 * equity::SCALE);
            game_state.players[1].score = equity::Equity::new(280 * equity::SCALE);
            // A E: 1 point each in both
            game_state.players[1].rack = vec![1, 5];
            let mut final_scores = [0i32; 2];
            assert!(matches!(
                game_state
                    .check_game_ended(game_config, &mut final_scores)
                    .unwrap(),
                CheckGameEnded::PlayedOut
            ));
            final_scores.map(|score| score / equity::SCALE)
        };
        let (doubled, once) = (finals(&english), finals(&french));
        assert_eq!(doubled, [304, 280]);
        assert_eq!(once, [302, 278]);
        assert_eq!(doubled[0] - doubled[1], once[0] - once[1]);
    }

    // a play the rack cannot make is refused and changes nothing: no tile on
    // the board, no score, the rack's tiles all still there
    #[test]
    fn a_refused_play_changes_nothing() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = GameState::new(&game_config);
        game_state.players[0]
            .rack
            .extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        game_state.zero_turns = 3;
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        // A, B, then a Z the rack lacks
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [1, 2, 26][..].into(),
            score: equity::Equity::new(10),
        };
        assert!(game_state.play(&game_config, &mut rng, &play).is_err());
        assert!(game_state.board_tiles.iter().all(|&tile| tile == 0));
        assert_eq!(game_state.players[0].score, equity::Equity::ZERO);
        assert_eq!(game_state.zero_turns, 3);
        let mut rack = game_state.players[0].rack.clone();
        rack.sort_unstable();
        assert_eq!(rack, [1, 2, 3, 4, 5, 6, 7]);
        // an exchange of a tile the rack lacks, the same
        let play = movegen::Play::Exchange {
            tiles: [7, 7][..].into(),
        };
        assert!(game_state.play(&game_config, &mut rng, &play).is_err());
        let mut rack = game_state.players[0].rack.clone();
        rack.sort_unstable();
        assert_eq!(rack, [1, 2, 3, 4, 5, 6, 7]);
        let turn = game_state.turn;
        let player = game_state.players[0].clone();
        game_state.players = vec![player; usize::from(u8::MAX) + 1].into_boxed_slice();
        assert!(game_state.next_turn().is_err());
        assert_eq!(game_state.turn, turn);
        game_state.players = Box::new([]);
        assert!(game_state.next_turn().is_err());
    }

    // a placement scoring nothing still ends a run of scoreless turns, which
    // are exchanges, passes, and moves challenged off, never placements
    #[test]
    fn a_placement_scoring_nothing_ends_a_scoreless_run() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = GameState::new(&game_config);
        game_state.players[0].rack.extend_from_slice(&[1, 2]);
        game_state.zero_turns = 5;
        game_state.pass_turns = 5;
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [1][..].into(),
            score: equity::Equity::ZERO,
        };
        game_state.play(&game_config, &mut rng, &play).unwrap();
        assert_eq!((game_state.zero_turns, game_state.pass_turns), (0, 0));
        assert!(!game_state.scoreless_turns_ended(&game_config));
    }

    // a whole success takes tiles off exactly as swap_remove did
    #[test]
    fn use_tiles_keeps_swap_removes_order() {
        let mut rack = vec![1, 2, 3, 1, 5, 6, 7];
        use_tiles(&mut rack, [1, 6]).unwrap();
        let mut old = vec![1, 2, 3, 1, 5, 6, 7];
        for tile in [1, 6] {
            let pos = old.iter().rposition(|&t| t == tile).unwrap();
            old.swap_remove(pos);
        }
        assert_eq!(rack, old);
    }
}
