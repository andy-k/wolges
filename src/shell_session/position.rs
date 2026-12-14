// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Game, GameRng, Session};
use rand::{Rng, SeedableRng};
use std::fmt::Write as _;
use wolges::{display, equity, error, game_config, game_state};

// a position a game starts from, typed in whole: its board, each player's
// score in points, the seat to move, the scoreless turns and the passes in a
// row so far, and each player's exchanges made
pub(super) struct Position {
    board: Box<[u8]>,
    scores: [i32; 2],
    turn: u8,
    zero_turns: u16,
    pass_turns: u16,
    exchanges: [i16; 2],
}

impl Clone for Position {
    fn clone(&self) -> Self {
        Self {
            board: self.board.clone(),
            scores: self.scores,
            turn: self.turn,
            zero_turns: self.zero_turns,
            pass_turns: self.pass_turns,
            exchanges: self.exchanges,
        }
    }
}

impl Position {
    // the seat to move first
    pub(super) fn turn(&self) -> u8 {
        self.turn
    }

    // the position as GCG notes, each a line: the board as position types it,
    // then the scores, the seat to move, the scoreless turns and the passes in
    // a row, and the exchanges each player made
    pub(super) fn write_notes(
        &self,
        game_config: &game_config::GameConfig,
        text: &mut String,
    ) -> error::Returns<()> {
        let board = display::BoardFenner::new(
            game_config.alphabet(),
            game_config.board_layout(),
            &self.board,
        );
        writeln!(text, "#note {NOTE}{board}")?;
        let [score0, score1] = self.scores;
        let [exchanges0, exchanges1] = self.exchanges;
        writeln!(
            text,
            "#note {NOTE}scores {score0} {score1} turn {} zeros {} passes {} exchanges {exchanges0} {exchanges1}",
            self.turn + 1,
            self.zero_turns,
            self.pass_turns
        )?;
        Ok(())
    }

    // into state, the position, its racks dealt in turn from a bag shuffled by
    // rng: the board's tiles taken out of the bag first, as many of each as
    // the board holds, refused where the rules' set has fewer
    pub(super) fn deal(
        &self,
        game_config: &game_config::GameConfig,
        state: &mut game_state::GameState,
        rng: &mut GameRng,
    ) -> error::Returns<()> {
        state.reset();
        for (square, &tile) in state.board_tiles.iter_mut().zip(self.board.iter()) {
            if tile != 0 {
                let off = if tile & 0x80 != 0 { 0 } else { tile };
                (state.bag.remove_tile(off))
                    .ok_or("the board holds more of a tile than the rules' set")?;
                *square = tile;
            }
        }
        for (player, (&score, &exchanges)) in
            (state.players.iter_mut()).zip(self.scores.iter().zip(&self.exchanges))
        {
            player.score = (equity::Points::new(score).checked_scaled()).ok_or("score overflow")?;
            player.num_exchanges = exchanges;
        }
        state.turn = self.turn;
        state.zero_turns = self.zero_turns;
        state.pass_turns = self.pass_turns;
        state.bag.shuffle(rng);
        let rack_size = game_config.rack_size() as usize;
        for (seat, player) in state.players.iter_mut().enumerate() {
            state.bag.replenish(&mut player.rack, rack_size, seat);
        }
        Ok(())
    }
}

// what each note write_notes writes begins with
const NOTE: &str = "starting position: ";

// the position command, without its seed, of notes that are the pair
// write_notes writes: none if they are any other notes
pub(super) fn command_of_notes(notes: &[&str]) -> Option<String> {
    let [board, rest] = notes else {
        return None;
    };
    let board = board.strip_prefix(NOTE)?;
    let rest = rest.strip_prefix(NOTE)?;
    (!board.contains(char::is_whitespace) && rest.starts_with("scores "))
        .then(|| format!("position {board} {rest}"))
}

const USAGE: &str = "position FEN scores POINTS POINTS turn N zeros ZEROS passes PASSES exchanges EXCHANGES EXCHANGES [seed SEED]";

impl Session {
    // position FEN scores POINTS POINTS turn N zeros ZEROS passes PASSES
    // exchanges EXCHANGES EXCHANGES [seed SEED]: a new game from a position
    // typed in whole, its racks dealt from a bag shuffled from SEED (a random
    // one if not given); the line it is logged as, with its seed
    pub(super) fn position_command(&mut self, args: &[String]) -> error::Returns<String> {
        let [
            board_text,
            scores,
            score0,
            score1,
            turn,
            n,
            zeros,
            zero_turns,
            passes,
            pass_turns,
            exchanges,
            exchanges0,
            exchanges1,
            rest @ ..,
        ] = args
        else {
            return Err(USAGE.into());
        };
        let words = [scores, turn, zeros, passes, exchanges];
        if words.map(String::as_str) != ["scores", "turn", "zeros", "passes", "exchanges"] {
            return Err(USAGE.into());
        }
        let seed = match rest {
            [] => GameRng::try_from_rng(&mut rand::rngs::SysRng)?.next_u64(),
            [seed, value] if seed == "seed" => value.parse::<u64>().map_err(|_| USAGE)?,
            _ => return Err(USAGE.into()),
        };
        let seats = self.seats.len();
        let n = n.parse::<usize>().map_err(|_| USAGE)?;
        if !(1..=seats).contains(&n) {
            return Err(format!("turn 1 to {seats}").into());
        }
        let exchanges = [exchanges0, exchanges1].map(|made| made.parse::<i16>());
        let [Ok(exchanges0), Ok(exchanges1)] = exchanges else {
            return Err(USAGE.into());
        };
        if exchanges0 < 0 || exchanges1 < 0 {
            return Err("exchanges are 0 or more".into());
        }
        let mut parser = display::BoardFenParser::new(
            self.game_config.alphabet(),
            self.game_config.board_layout(),
        );
        let position = Position {
            board: parser.parse(board_text)?.into(),
            scores: [
                score0.parse().map_err(|_| USAGE)?,
                score1.parse().map_err(|_| USAGE)?,
            ],
            turn: (n - 1) as u8,
            zero_turns: zero_turns.parse().map_err(|_| USAGE)?,
            pass_turns: pass_turns.parse().map_err(|_| USAGE)?,
            exchanges: [exchanges0, exchanges1],
        };
        self.change(|game| {
            *game = Some(Game {
                seed,
                start: Vec::new(),
                turns: Vec::new(),
                at: 0,
                rack: None,
                lines: Vec::new(),
                nonstandard: false,
                position: Some(position),
                file: None,
            });
            Ok(())
        })?;
        // its players named by their default names, as new names them
        self.names.clone_from(&self.default_names);
        // no list of moves shown is of the new game
        self.listed = None;
        self.board()?;
        Ok(format!(
            "position {board_text} scores {score0} {score1} turn {n} zeros {zero_turns} passes {pass_turns} exchanges {exchanges0} {exchanges1} seed {seed}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::gcg_moves;
    use super::super::tests::{run, session};
    use wolges::game_state;

    // CAT across the middle row, scores 120 to 98, player 2 to move, one
    // scoreless turn and no pass in a row, player 1 having exchanged once: the
    // state is that position with full racks dealt from what is left; a move
    // from it plays on; the log replays it whole
    #[test]
    fn a_position_typed_in_whole_starts_a_game() {
        let mut session = session();
        let board = "15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15";
        let line =
            format!("position {board} scores 120 98 turn 2 zeros 1 passes 0 exchanges 1 0 seed 7");
        run(&mut session, &line).unwrap();
        let state = &session.state;
        assert_eq!(state.turn, 1);
        assert_eq!((state.zero_turns, state.pass_turns), (1, 0));
        let points = |seat: usize| state.players[seat].score.descaled().raw();
        assert_eq!((points(0), points(1)), (120, 98));
        assert_eq!(state.players[0].num_exchanges, 1);
        assert_eq!(&state.board_tiles[7 * 15 + 6..][..3], [3, 1, 20]);
        assert!(state.players.iter().all(|player| player.rack.len() == 7));
        let on_board = state.board_tiles.iter().filter(|&&tile| tile != 0).count();
        assert_eq!(state.bag.len() + 14 + on_board, 100);
        // player 2 moves, then player 1
        for line in ["rack TEA", "play 9F TEA"] {
            run(&mut session, line).unwrap();
        }
        assert_eq!(session.state.turn, 0);
        assert_eq!(session.state.zero_turns, 0);
        let log = session.log.lines().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(log[0], line);
        let mut again = session_like(&log);
        assert_eq!(again.state.board_tiles, session.state.board_tiles);
        assert_eq!(again.state.turn, session.state.turn);
        assert!(
            run(
                &mut again,
                "position 15 scores 0 0 turn 1 zeros 0 passes 0 exchanges 0 0"
            )
            .is_err()
        );
        assert!(run(&mut again, &line.replace("turn 2", "turn 3")).is_err());
        // GCG writes the moves after the position, given as notes
        let gcg = session.gcg_text().unwrap();
        assert!(
            gcg.contains(&format!("#note starting position: {board}\n")),
            "{gcg}"
        );
        let told = "#note starting position: scores 120 98 turn 2 zeros 1 passes 0 exchanges 1 0\n";
        assert!(gcg.contains(told), "{gcg}");
        assert!(gcg.contains(" 9F TEA "), "{gcg}");
    }

    // a game started from a position, saved as GCG, loads back from its notes
    // to the same board, scores, and seat to move, and saves the same again
    #[test]
    fn a_gcg_of_a_position_loads_from_it() {
        let mut first = session();
        let board = "15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15";
        let line =
            format!("position {board} scores 120 98 turn 2 zeros 1 passes 0 exchanges 1 0 seed 7");
        for line in [line.as_str(), "rack TEA", "play 9F TEA"] {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        let mut second = session();
        second.load_moves(&gcg_moves(&text).unwrap()).unwrap();
        let (state, again) = (&first.state, &second.state);
        assert_eq!(again.board_tiles, state.board_tiles);
        assert_eq!(again.turn, state.turn);
        assert_eq!((again.zero_turns, again.pass_turns), (0, 0));
        let points = |state: &game_state::GameState| {
            (state.players.iter())
                .map(|player| (player.score.descaled().raw(), player.num_exchanges))
                .collect::<Vec<_>>()
        };
        assert_eq!(points(again), points(state));
        assert_eq!(second.gcg_text().unwrap(), text);
        // a file saved so, a move taken back from it: the board the notes give
        // takes the move through its tile
        let text = concat!(
            "#character-encoding UTF-8\n",
            "#note starting position: 15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15\n",
            "#note starting position: scores 272 444 turn 1 zeros 0 passes 0 exchanges 0 0\n",
            "#player1 p1 player 1\n",
            "#player2 p2 player 2\n",
            "#lexicon tiny\n",
            ">p1: AE 8E AE... +7 279\n",
            ">p1: AE -- -7 272\n",
            "#rack1 AE\n",
            "#rack2 J\n",
        );
        let mut third = session();
        third.load_moves(&gcg_moves(text).unwrap()).unwrap();
        assert_eq!(third.gcg_text().unwrap(), text);
        let state = &third.state;
        assert_eq!(points(state), [(272, 0), (444, 0)]);
        assert_eq!(state.turn, 1);
        assert_eq!(&state.board_tiles[7 * 15 + 4..][..5], [0, 0, 3, 1, 20]);
        // a note before the first move that is not the pair is no position:
        // kept as a note on the game, which starts from an empty board
        let lone = "#note starting position: 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15\n";
        let text = format!("{lone}>p1: AETAETE 8G AT +4 4\n");
        let mut fourth = session();
        fourth.load_moves(&gcg_moves(&text).unwrap()).unwrap();
        let gcg = fourth.gcg_text().unwrap();
        assert!(gcg.contains(&format!("{lone}>p1: ")), "{gcg}");
        assert!(fourth.game.as_ref().unwrap().position.is_none());
        // the pair, then another note: the position, and the note kept
        let notes = concat!(
            "#note starting position: 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15\n",
            "#note starting position: scores 0 0 turn 1 zeros 0 passes 0 exchanges 0 0\n",
            "#note before any move\n",
        );
        let text = format!("{notes}>p1: AETAETE 8G AT +4 4\n");
        let mut fifth = session();
        fifth.load_moves(&gcg_moves(&text).unwrap()).unwrap();
        let gcg = fifth.gcg_text().unwrap();
        assert!(gcg.contains("#note before any move\n>p1: "), "{gcg}");
        assert!(fifth.game.as_ref().unwrap().position.is_some());
        // a game from no position takes no second such note before its first
        // move, which would read back as one
        let mut sixth = session();
        run(&mut sixth, "new 7").unwrap();
        run(
            &mut sixth,
            "note starting position: 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15",
        )
        .unwrap();
        let pair = "note starting position: scores 0 0 turn 1 zeros 0 passes 0 exchanges 0 0";
        assert!(run(&mut sixth, pair).is_err());
    }

    // a session that ran these lines, as source runs them
    fn session_like(lines: &[String]) -> super::Session {
        let mut session = session();
        for line in lines {
            let words = line
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>();
            super::super::tests::run_words(&mut session, line, &words, false).unwrap();
        }
        session
    }
}
