// Copyright (C) 2020-2026 Andy Kurnia.

use super::{ChallengeRule, PlayerKind, Session, commands};
use crate::game_kind::{Arms, GameKind};
use crate::play_scorer::Scores as _;
use crate::{cgp, display, equity, error, movegen, text};
use std::io::Write;

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // cgp load CGP (the rest of the line), cgp save, and cgp save FILE
    pub(super) fn cgp_command(&mut self, what: &commands::Cgp) -> error::Returns<()> {
        match what {
            commands::Cgp::Load { cgp } => {
                self.cgp_load(&cgp.join(" "))?;
                self.mark_saved();
                Ok(())
            }
            commands::Cgp::Save { file: None } => {
                let text = self.cgp_text()?;
                writeln!(self.out(), "{text}")?;
                Ok(())
            }
            commands::Cgp::Save { file: Some(path) } => {
                let text = self.cgp_text()?;
                crate::whole_file::write_whole(path, false, |file| Ok(writeln!(file, "{text}")?))?;
                self.mark_saved();
                Ok(())
            }
        }
    }

    // a new game from a CGP line, from a fresh seed: each player given, the
    // side to move player 1, its lines run and logged as the commands they
    // mean; its last move, where it has one that can be played, played into
    // the position before it, so that what follows reads it as any move, and
    // else left out (said so); the passes in a row and the exchanges made 0, a
    // CGP line having neither. Its lexicon, if not the session's, and the
    // rules' numbers it gives otherwise, are said; its challenge rule set,
    // where the shell has one like it; the rest of its operations read and
    // left
    pub(super) fn cgp_load(&mut self, text: &str) -> error::Returns<()> {
        let game_config = &self.game_config.clone();
        let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
        let read = cgp::Cgp::read(text, alphabet, game_config.board_layout())?;
        let players = self.players.len();
        if read.racks.len() != players {
            return Err(format!(
                "the position has {} {}, the shell {players}",
                read.racks.len(),
                text::plural(&read.racks.len(), "player", "players")
            )
            .into());
        }
        let mut said = Vec::new();
        // an option that takes a value and was given none is ignored, and the
        // load says so
        for name in ["bb", "cr", "etl", "lex", "mcnz"] {
            if read.op(name).is_some_and(<[String]>::is_empty) {
                said.push(format!("the option {name} has no value: ignored"));
            }
        }
        if let Some([lexicon, ..]) = read.op("lex")
            && self.lexicon_name() != Some(lexicon.as_str())
        {
            said.push(match self.lexicon_name() {
                Some(ours) => {
                    format!("the position's lexicon is {lexicon}; the session's is {ours}")
                }
                None => format!("the position's lexicon is {lexicon}; the session has none loaded"),
            });
        }
        let rack_size = game_config.rack_size();
        let numbers = [
            (
                "bb",
                "played bonus",
                i64::from(game_config.num_played_bonus(rack_size)),
            ),
            (
                "etl",
                "exchange tile limit",
                i64::from(game_config.exchange_tile_limit()),
            ),
            (
                "mcnz",
                "zeros to end",
                i64::from(game_config.num_zeros_to_end()),
            ),
        ];
        for (name, what, ours) in numbers {
            if let Some([value, ..]) = read.op(name)
                && value.parse::<i64>().ok() != Some(ours)
            {
                said.push(format!(
                    "the position's {what} is {value}, the rules' {ours}"
                ));
            }
        }
        let challenges = match read.op("cr") {
            Some([rule, ..]) => match rule.as_str() {
                "single" => Some("challenges single"),
                "double" => Some("challenges double"),
                "triple" => Some("challenges triple"),
                "5pt" => Some("challenges bonus 5 word"),
                "10pt" => Some("challenges bonus 10 word"),
                rule => {
                    said.push(format!(
                        "the position's challenge rule {rule} is none the shell has: the session's kept"
                    ));
                    None
                }
            },
            _ => None,
        };
        let last = match read.last_move(alphabet, dim) {
            Some(Ok(last)) => Some(last),
            Some(Err(e)) => {
                said.push(format!("the last move is not read ({e}): left out"));
                None
            }
            None => None,
        };
        for line in said {
            writeln!(self.out(), "{line}")?;
        }
        let seed = super::GameSeed::random()?;
        let printing = self.printing;
        self.printing = false;
        let loaded = (|| -> error::Returns<()> {
            for player in 0..players {
                if !matches!(self.players[player], PlayerKind::Given) {
                    self.run_line(&format!("player {} given", player + 1))?;
                }
            }
            let logged = self.log.ends.len();
            let played = match &last {
                Some(last) => self.cgp_lines(&read, Some(last), seed.clone()),
                None => Err("no last move".into()),
            };
            if let Err(e) = played {
                if last.is_some() {
                    writeln!(
                        self.out(),
                        "the last move is not played ({e}): the position read without it"
                    )?;
                }
                self.log.truncate(logged);
                self.cgp_lines(&read, None, seed)?;
            }
            if let Some(challenges) = challenges {
                self.run_line(challenges)?;
            }
            if self.state.zero_turns != read.zero_turns {
                writeln!(
                    self.out(),
                    "the position's scoreless turns are {}, the shell's {}",
                    read.zero_turns,
                    self.state.zero_turns
                )?;
            }
            Ok(())
        })();
        self.printing = printing;
        if printing {
            self.board()?;
            self.kibitz(false)?;
        }
        loaded
    }

    // the commands a CGP line runs, with its last move or not: the position
    // (before the last move, if given, its mover to move), the last move, the
    // tiles known on the other racks (unless its operations say they are not
    // known, oru), then the side to move's rack
    fn cgp_lines(
        &mut self,
        read: &cgp::Cgp,
        last: Option<&(cgp::Move, Option<i32>)>,
        seed: super::GameSeed,
    ) -> error::Returns<()> {
        let game_config = &self.game_config.clone();
        let (alphabet, dim) = (
            game_config.alphabet().recorded(),
            game_config.board_layout().dim(),
        );
        let players = self.players.len();
        let mut board = read.board.clone();
        let mut scores = read.scores.clone();
        let (mut turn, mut zeros) = (1, read.zero_turns);
        let mut lines = Vec::new();
        // a score given, to check the board's against
        let mut scored = None;
        if let Some((last, score)) = last {
            turn = players;
            let place_line = |place: &cgp::Place| -> error::Returns<String> {
                let mut text = String::new();
                place.write(alphabet, &mut text)?;
                Ok(format!("play {}", text.replacen('.', " ", 1)))
            };
            match last {
                cgp::Move::Place(place) => {
                    place.take_off(dim, &mut board)?;
                    let points = match score {
                        Some(score) => *score,
                        None => self.cgp_board_score(&board, place)?,
                    };
                    let mover = &mut scores[players - 1];
                    *mover = mover.checked_sub(points).ok_or("score overflow")?;
                    zeros = 0;
                    scored = Some(points);
                    lines.push(place_line(place)?);
                }
                cgp::Move::Phony(place) => {
                    if !place.fits(dim, &board) {
                        return Err("the phony does not fit the board".into());
                    }
                    zeros = zeros.saturating_sub(1);
                    lines.push(place_line(place)?);
                    lines.push("withdraw".to_string());
                }
                cgp::Move::Exchange(tiles) => {
                    zeros = zeros.saturating_sub(1);
                    lines.push(format!("play exch {}", alphabet.fmt_rack(tiles)));
                }
                cgp::Move::Hidden(n) => {
                    zeros = zeros.saturating_sub(1);
                    lines.push(format!("play exch {n}"));
                }
                cgp::Move::Pass => {
                    zeros = zeros.saturating_sub(1);
                    lines.push("play pass".to_string());
                }
            }
        }
        let fen = display::BoardFenner::new(alphabet, game_config.board_layout(), &board);
        let points = scores.iter().map(i32::to_string).collect::<Vec<_>>();
        let exchanges = vec!["0"; points.len()];
        self.run_line(&format!(
            "position {fen} --scores {} --turn {turn} --zeros {zeros} --passes 0 --exchanges {} --seed {seed}",
            points.join(" "),
            exchanges.join(" ")
        ))?;
        for line in lines {
            self.run_file_line(&line)?;
            // the score given, where the board makes another: a misscore
            if let Some(points) = scored.take() {
                let game = self.game.as_ref().ok_or("no game")?;
                if let Some(movegen::Play::Place { score, .. }) =
                    game.turns.last().map(|turn| &turn.play)
                {
                    let board = score.descaled().raw();
                    if board != points {
                        writeln!(
                            self.out(),
                            "the last move scored {points} where the board makes {board}: a misscore"
                        )?;
                        self.run_file_line(&format!("adjust {}", points - board))?;
                    }
                }
            }
        }
        if read.op("oru").is_none() {
            for (player, rack) in read.racks.iter().enumerate().skip(1) {
                if !rack.is_empty() {
                    self.run_line(&format!("rack {} {}", player + 1, alphabet.fmt_rack(rack)))?;
                }
            }
        }
        if !read.racks[0].is_empty() {
            self.run_line(&format!("rack {}", alphabet.fmt_rack(&read.racks[0])))?;
        }
        Ok(())
    }

    // what the board makes of a placement on board, before it
    fn cgp_board_score(&mut self, board: &[u8], place: &cgp::Place) -> error::Returns<i32> {
        let walk = self.walk_vocab()?;
        let snapshot = movegen::BoardSnapshot::new(board, &self.game_config, &walk, &self.klv);
        let play = movegen::Play::Place {
            down: place.down,
            lane: place.lane,
            idx: place.idx,
            word: place.word()[..].into(),
            score: equity::Equity::ZERO,
        };
        Ok(self.play_scorer.compute_score(&snapshot, &play) / equity::SCALE)
    }

    // the position shown as a CGP line: the board, the racks from the side to
    // move's on (the computer's as none, it being hidden; a player given's as
    // what is known of it), the scores in that order, the scoreless turns in a
    // row, and as operations, the lexicon's name, the challenge rule where CGP
    // names one like it, and the last move shown, with its score
    pub(super) fn cgp_text(&self) -> error::Returns<String> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let game_config = &self.game_config.clone();
        let (alphabet, dim) = (
            game_config.alphabet().recorded(),
            game_config.board_layout().dim(),
        );
        let state = &self.state;
        let players = state.players.len();
        let order = (0..players)
            .map(|k| (usize::from(state.turn) + k) % players)
            .collect::<Vec<_>>();
        let racks = (order.iter())
            .map(|&player| match self.tiles_hidden(player) {
                true => Vec::new(),
                false => state.players[player].rack.clone(),
            })
            .collect();
        let scores = (order.iter())
            .map(|&player| state.players[player].score.descaled().raw())
            .collect();
        let mut ops = Vec::new();
        if let Some(lexicon) = self.lexicon_name() {
            ops.push(("lex".to_string(), vec![lexicon.to_string()]));
        }
        let rule = match self.challenge_rule {
            ChallengeRule::Double => Some("double"),
            ChallengeRule::Triple => Some("triple"),
            ChallengeRule::Bonus { points: 0, .. } => Some("single"),
            ChallengeRule::Bonus {
                points: 5,
                per_word: true,
            } => Some("5pt"),
            ChallengeRule::Bonus {
                points: 10,
                per_word: true,
            } => Some("10pt"),
            // CGP names no other bonus, nor a cost to the challenger
            ChallengeRule::Bonus { .. } | ChallengeRule::Minus { .. } => None,
        };
        if let Some(rule) = rule {
            ops.push(("cr".to_string(), vec![rule.to_string()]));
        }
        if let (Some(shown), Some(turn)) = (
            self.moves_shown.last(),
            game.at.checked_sub(1).and_then(|at| game.turns.get(at)),
        ) {
            let written = match &turn.play {
                movegen::Play::Exchange { tiles } if tiles.is_empty() => (cgp::Move::Pass, None),
                movegen::Play::Exchange { tiles }
                    if turn.hidden || self.tiles_hidden(shown.player) =>
                {
                    (cgp::Move::Hidden(tiles.len()), None)
                }
                movegen::Play::Exchange { tiles } => (cgp::Move::Exchange(tiles.to_vec()), None),
                movegen::Play::Place {
                    down,
                    lane,
                    idx,
                    word,
                    score,
                } => {
                    let at = (*down, *lane, *idx);
                    let place = cgp::Place::of_word(dim, &shown.board_before, at, word)?;
                    match turn.withdrawn() {
                        true => (cgp::Move::Phony(place), None),
                        false => (
                            cgp::Move::Place(place),
                            Some(score.descaled().raw() + turn.adjust()),
                        ),
                    }
                }
            };
            let mut text = String::new();
            written.0.write(alphabet, &mut text)?;
            let mut operands = vec![text];
            operands.extend(written.1.map(|points| points.to_string()));
            ops.push(("lm".to_string(), operands));
        }
        let made = cgp::Cgp {
            board: state.board_tiles.to_vec(),
            racks,
            scores,
            zero_turns: state.zero_turns,
            ops,
        };
        Ok(made.write(alphabet, game_config.board_layout()))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // a CGP line loads into the position it says, each rack known as it gives
    // it, and saved again is the same line; its last move is played into the
    // position before it
    #[test]
    fn a_cgp_line_loads_and_saves_back_the_same() {
        let mut session = session();
        let line = "15/15/15/15/15/15/15/7T7/7A7/15/15/15/15/15/15 AET/EE 12/3 0 -lex tiny -cr double -lm H8.(T)A 2";
        run(&mut session, &format!("cgp load {line}")).unwrap();
        assert_eq!(session.cgp_text().unwrap(), line);
        let state = &session.state;
        assert_eq!(state.turn, 0);
        assert_eq!(state.players[0].rack, [1, 5, 20]);
        assert_eq!(state.players[1].rack, [5, 5]);
        let points = |player: usize| state.players[player].score.descaled().raw();
        assert_eq!((points(0), points(1)), (12, 3));
        let game = session.game.as_ref().unwrap();
        assert_eq!((game.turns.len(), game.at), (1, 1));
        // the log replays it
        let log = session.log.lines().map(str::to_string).collect::<Vec<_>>();
        let mut again = session_like(&log);
        assert_eq!(again.cgp_text().unwrap(), line);
        run(&mut again, "play 8H TAE").unwrap();
        assert_ne!(again.cgp_text().unwrap(), line);
    }

    // a last move scored other than the board makes is a misscore; one that
    // does not fit the board is left out and the position read without it; an
    // exchange of tiles no one saw, a pass, and a phony are written back as
    // read
    #[test]
    fn a_last_move_is_played_where_it_can_be() {
        let mut session = session();
        let line = "15/15/15/15/15/15/15/7TA6/15/15/15/15/15/15/15 A/ 0/9 0 -lm 8H.TA 9";
        run(&mut session, &format!("cgp load {line}")).unwrap();
        let saved = line.replace(" 0 -lm", " 0 -lex tiny -cr 5pt -lm");
        assert_eq!(session.cgp_text().unwrap(), saved);
        let game = session.game.as_ref().unwrap();
        assert_eq!(game.turns[0].adjust(), 5);
        let bad = "15/15/15/15/15/15/15/7TA6/15/15/15/15/15/15/15 A/ 0/9 0 -lm 8A.TA 9";
        run(&mut session, &format!("cgp load {bad}")).unwrap();
        assert_eq!(session.game.as_ref().unwrap().turns.len(), 0);
        for (last, known) in [
            ("ex.3", ""),
            ("pass", ""),
            ("phony.J8.EE", "EE"),
            ("ex.AE", ""),
        ] {
            let board = "15/15/15/15/15/15/15/7TA6/15/15/15/15/15/15/15";
            let line = format!("{board} A/{known} 0/9 1 -lex tiny -cr 5pt -lm {last}");
            run(&mut session, &format!("cgp load {line}")).unwrap();
            assert_eq!(session.game.as_ref().unwrap().turns.len(), 1, "{last}");
            assert_eq!(session.cgp_text().unwrap(), line);
        }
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
