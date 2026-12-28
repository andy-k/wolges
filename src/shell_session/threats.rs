// Copyright (C) 2020-2027 Andy Kurnia.

use super::{PlayerKind, Session, commands, completed, coordinates};
use crate::game_kind::{Arms, GameKind, ScorerOf};
use crate::{
    display, equity, error, game_config, game_state, glance, klv, kwg, move_filter, move_picker,
    movegen, notation, opponent, sim, text,
};
use crate::{movegen::Moves as _, play_scorer::Scores as _};
use std::fmt::Write as _;
use std::io::Write;

type Question<M> = crate::threats::Threats<M>;
type Room<M> = crate::threats::ThreatsRoom<M>;

// the last threats question asked, weighed as far as it was: the question, the
// tables it walks, the board it is of, whose plays they are and after what, as
// its answer says it, and how it was asked and the position shown it was asked
// of, so that it is asked again only to go on with it
pub(super) struct HeldThreats<M: movegen::Moves> {
    question: Question<M>,
    rules: std::sync::Arc<game_config::GameConfig>,
    vocab: movegen::Vocab<kwg::Node24>,
    no_leaves: std::sync::Arc<klv::Klv<kwg::Node24>>,
    board: Vec<u8>,
    of: String,
    asked: commands::Threats,   // how it was asked
    listing: Listing,           // how they list it
    position: super::EndgameOf, // the position shown it was asked of
}

// how a threats answer is listed: how many plays (none: as the question was
// asked), those placing a tile on a square (its row and column) only, whether
// each square is listed too, and whether the board is shown with each empty
// square's chance of any play there
struct Listing {
    count: Option<usize>,
    square: Option<[usize; 2]>,
    squares: bool,
    grid: bool,
}

impl Listing {
    // refuses what an answer over racks drawn, asked for as another listing
    // says, does not hold
    fn is_told_by(&self, asked: &Self) -> error::Returns<()> {
        if self.square.is_some() && self.square != asked.square {
            return Err("threats show: the question was not asked of that square".into());
        }
        if self.count > asked.count {
            return Err("threats show: the question was not asked for that many plays".into());
        }
        if (self.squares || self.grid) && !(asked.squares || asked.grid) {
            return Err("threats show: the question was not asked of the squares".into());
        }
        Ok(())
    }
}

const USAGE: &str = "threats [MOVE] --count N [--square SQUARE] [--squares] [--grid] [--unseen TILES] [--seed S] [--known TILES] [--kept LEAVE WEIGHT ...], or threats show [--count N] [--square SQUARE] [--squares] [--grid]";

impl<M: movegen::Moves> HeldThreats<M> {
    // whether the question walks the graph at this address
    pub(super) fn walks_graph(&self, addr: usize) -> bool {
        std::ptr::from_ref(self.vocab.words()).addr() == addr
    }
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    pub(super) fn sim_cut_bingo_add(
        &mut self,
        made: &mut super::rollouts::SimBox<K::Moves, LEAN>,
        field: &mut K::Moves,
    ) -> error::Returns<()> {
        let Some((most, millis)) = self.sim_cut_bingo else {
            return Ok(());
        };
        let (tally, rack) = (
            &mut self.infer_scratch.unseen,
            &self.state.current_player().rack,
        );
        self.game_config
            .tiles_off_board_of::<ScorerOf<K>>(&self.state.board_tiles, tally)?;
        if !self.public_view {
            self.game_config.take_rack(tally, rack)?;
        }
        let (vocab, klv) = (self.vocab()?, self.klv.clone());
        move_picker::gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            field,
            &movegen::BoardSnapshot::new(&self.state.board_tiles, &self.game_config, &vocab, &klv),
            &self.state.current_player().rack,
            self.state.current_player().num_exchanges,
            usize::MAX,
        )?;
        let rules = std::sync::Arc::clone(&self.game_config);
        let walk = self.walk_vocab()?;
        let no_leaves = self.klvs_read[&super::no_leaves()].clone();
        let tables = crate::threats::ThreatsTables {
            game_config: &rules,
            vocab: &walk,
            no_leaves: &no_leaves,
        };
        let seed = self.position_seed().cast();
        let racks = match K::Moves::infers_by_rack() {
            true => Some(usize::try_from(move_picker::DEFAULT_NUM_SIM_ITERS)?),
            false => None,
        };
        let mut room = (self.threats_room.take()).unwrap_or_else(|| Room::new(None));
        let (mut board, mut chances) = (Vec::new(), Vec::new());
        let t0 = std::time::Instant::now();
        let now = || t0.elapsed().as_secs_f64() * 1000.0;
        let cut = crate::threats::cut_bingo(
            &tables,
            &mut room,
            crate::threats::CutBingo {
                board_tiles: &self.state.board_tiles,
                unseen: &self.infer_scratch.unseen,
                plays: field.plays(),
                most: most.get(),
                racks,
                millis,
                seed,
            },
            (&mut board, &mut chances),
            &now,
        );
        self.threats_room = Some(room);
        let inexact = cut?;
        if inexact > 0 {
            let total = field.plays().len();
            let by = match racks {
                Some(_) => "fewer racks than a sim has iterations",
                None => "racks drawn, not all counted",
            };
            writeln!(
                self.out(),
                "sim cutbingo: {inexact} of {total} plays weighed by {by}"
            )?;
        }
        for &(_, at) in &chances {
            let valued = &field.plays()[at];
            let held = sim::HeldPlay {
                play: valued.play.clone(),
                static_equity: f64::from(valued.equity.raw()) / f64::from(equity::SCALE),
                challenged_off: false,
            };
            made.change(sim::SimChange::Add, &held);
        }
        Ok(())
    }

    // how a threats answer is listed: count N plays, --square SQUARE (a
    // coordinate, as 8H or H8), --squares, and --grid
    fn read_listing(
        &self,
        count: Option<usize>,
        shown: &commands::Shown,
    ) -> error::Returns<Listing> {
        let dim = self.game_config.board_layout().dim();
        let square = match &shown.square {
            None => None,
            Some(at) => {
                let at = notation::parse_coord(at, dim).ok_or("no such coordinate")?;
                let (row, col) = if at.down {
                    (at.idx, at.lane)
                } else {
                    (at.lane, at.idx)
                };
                Some([row as usize, col as usize])
            }
        };
        Ok(Listing {
            count,
            square,
            squares: shown.squares,
            grid: shown.grid,
        })
    }

    // threats [MOVE] --count N [...]: what the opponent may play next, its N
    // best plays by score, over every rack they may hold, weighed by its
    // chance: after MOVE, the next player's, the mover's draw unseen; else the
    // side to move's. The tiles unseen are those the other cannot see (as
    // infer mover or public says), or --unseen TILES; --known TILES and --kept
    // LEAVE WEIGHT ... say what is known of the opponent's rack, else a player
    // given's tiles, and after MOVE the inference of the opponent's last
    // moves. Weighed to the end, as a job (ps saying how far it has got, a
    // stop or kill stopping it). threats show [...]: the last question again:
    // its N best plays (as asked if not given), only those placing a tile on
    // SQUARE, with --squares each square reached, with --grid the board
    pub(super) fn threats_command(
        &mut self,
        asked: &commands::Threats,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        if let Some(commands::ThreatsShow::Show { count, shown }) = &asked.show {
            let listing = self.read_listing(*count, shown)?;
            let flipped = self.flipped();
            let held = (self.threats.as_mut()).ok_or("no threats question yet: threats first")?;
            if K::Moves::infers_by_rack() {
                listing.is_told_by(&held.listing)?;
            }
            return write_answer(held, (&listing, flipped), out);
        }
        let listing = self.read_listing(asked.count, &asked.shown)?;
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        // the same question of the same position, stopped before its end, goes
        // on where it was
        let position = self.endgame_of();
        if let Some(mut held) = self.threats.take() {
            if held.asked == *asked && held.position.same_as(&position) {
                self.weigh_threats(&mut held, &listing)?;
                let listing = std::mem::replace(&mut held.listing, listing);
                let written = write_answer(&mut held, (&listing, self.flipped()), out);
                held.listing = listing;
                self.threats = Some(held);
                return written;
            }
            self.threats = Some(held);
        }
        // the move as play takes it (a word alone, or with its score; N, move
        // N of the last list of moves shown)
        let typed = &self.move_written_out(&asked.play)?;
        let unseen_typed = asked.unseen.is_some();
        if let Some(tiles) = &asked.unseen {
            let alphabet_len = self.game_config.alphabet().len() as usize;
            let (tally, read) = (&mut self.infer_scratch.unseen, &mut self.play_tiles);
            self.readers.typed_tiles(tiles, read)?;
            tally.clear();
            tally.resize(alphabet_len, 0);
            for &tile in read.iter() {
                tally[tile as usize] += 1;
            }
        }
        let told = self.read_told(&asked.told)?;
        let count = listing.count.ok_or(USAGE)?;
        // the last question gives its buffers back for the next
        let (mut board, mut of) = match self.threats.take() {
            Some(held) => {
                self.threats_room = Some(held.question.free());
                (held.board, held.of)
            }
            None => (Vec::new(), String::new()),
        };
        board.clear();
        board.extend_from_slice(&self.state.board_tiles);
        of.clear();
        let mover = self.state.turn as usize;
        let players = self.players.len();
        // the player whose plays are weighed; and in the scratch's tiles, the
        // rack of the one who watches them, as the shell holds it
        let opponent = if typed.is_empty() {
            let watcher = (mover + players - 1) % players;
            let rack = &mut self.infer_scratch.tiles;
            rack.clear();
            rack.extend_from_slice(&self.state.players[watcher].rack);
            write!(of, "player {}'s threats", mover + 1)?;
            mover
        } else {
            let play = self.threats_move(typed)?;
            glance::board_after(
                &self.game_config,
                &self.state.board_tiles,
                &play,
                &mut board,
            );
            write!(of, "player {}'s threats after", (mover + 1) % players + 1)?;
            for word in typed {
                write!(of, " {word}")?;
            }
            (mover + 1) % players
        };
        if !unseen_typed {
            let (tally, rack) = (&mut self.infer_scratch.unseen, &self.infer_scratch.tiles);
            self.game_config
                .tiles_off_board_of::<ScorerOf<K>>(&board, tally)?;
            if !self.public_view {
                self.game_config.take_rack(tally, rack)?;
            }
        }
        let known = match told.known {
            Some(known) => known,
            None if self.racks_given[opponent] => self.state.players[opponent].rack.clone(),
            None => Vec::new(),
        };
        let last_mover = self.moves_shown.last().map(|shown| shown.player);
        let inferred = match told.inferred {
            Some(n) => Some((n, self.inference_of_job(n)?)),
            None => None,
        };
        let kept = match told.kept {
            Some(kept) => kept,
            None if inferred.is_some() => Vec::new(),
            None if !typed.is_empty() && last_mover == Some(opponent) => self.kept_leaves()?,
            None => Vec::new(),
        };
        let rules = std::sync::Arc::clone(&self.game_config);
        let vocab = self.walk_vocab()?;
        let no_leaves = self.klvs_read[&super::no_leaves()].clone();
        let mut room = (self.threats_room.take()).unwrap_or_else(|| Room::new(None));
        // the racks drawn when a step's time runs out are drawn from the seed
        // given, else from the position's seed
        let seed = (asked.seed)
            .clone()
            .unwrap_or_else(|| self.position_seed().cast());
        let question = crate::threats::ThreatsQuestion {
            board_tiles: &board,
            unseen: &self.infer_scratch.unseen,
            opponent: opponent::OpponentRack {
                known,
                kept,
                inferred: (inferred.as_ref()).map(|(n, made)| (Some(*n as u32), made)),
            },
            count: Some(count),
            seed,
        };
        let made = Question::begin(&rules, &mut room, question).and_then(|mut made| {
            if !K::Moves::infers_by_rack() {
                made.keep_within(self.memory.clone());
                if let Err(e) = made.make_racks(None, &|| 0.0) {
                    room = made.free();
                    return Err(e);
                }
            }
            Ok(made)
        });
        self.threats_room = Some(room);
        let mut held = HeldThreats {
            question: made?,
            rules,
            vocab,
            no_leaves,
            board,
            of,
            asked: asked.clone(),
            listing: Listing {
                count: None,
                square: None,
                squares: false,
                grid: false,
            },
            position,
        };
        self.weigh_threats(&mut held, &listing)?;
        let written = write_answer(&mut held, (&listing, self.flipped()), out);
        held.listing = listing;
        self.threats = Some(held);
        written
    }

    // a move typed as play takes it, written with its coordinate as play
    // writes it: a word alone, or with its score, where it goes; N, move N of
    // the last list of moves shown (one withdrawn, a pass)
    pub(super) fn move_written_out(&mut self, typed: &[String]) -> error::Returns<Vec<String>> {
        if let [n] = typed
            && let Ok(n) = n.parse::<usize>()
        {
            let (play, withdrawn, _) = self.listed_move(n)?;
            let mut text = String::new();
            match withdrawn {
                true => text.push_str("pass"),
                false => self.write_play_text(&play, &mut text)?,
            }
            return Ok(text.split_whitespace().map(String::from).collect());
        }
        self.placed_by_word(typed)
    }

    // a move typed as play takes it, checked as the side to move's (a player
    // given holding what it needs), not played; and in the scratch's tiles,
    // that rack as the move leaves it
    fn threats_move(&mut self, typed: &[String]) -> error::Returns<movegen::Play> {
        let mut scratch = self.score_state.take();
        let state = match self.players[self.state.turn as usize] {
            PlayerKind::Given => {
                let (tiles, _, hidden) = self.tiles_needed(typed)?;
                let state =
                    scratch.get_or_insert_with(|| game_state::GameState::new(&self.game_config));
                state.clone_from(&self.state);
                let mover = state.turn as usize;
                state.players[mover].rack = match hidden {
                    true => tiles,
                    false => completed(&state.players[mover].rack, &tiles),
                };
                &*state
            }
            _ => &self.state,
        };
        let dim = self.game_config.board_layout().dim();
        let play = match typed {
            [pass] if pass == "pass" => movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            [exch, tiles] if exch == "exch" => {
                self.readers.typed_tiles(tiles, &mut self.play_tiles)?;
                movegen::Play::Exchange {
                    tiles: self.play_tiles[..].into(),
                }
            }
            [coord, word] => {
                let coord = notation::parse_coord(coord, dim).ok_or("no such coordinate")?;
                let (readers, v) = (&self.readers, &mut self.play_tiles);
                readers.place_word(&self.state.board_tiles, dim, &coord, word, v)?;
                movegen::Play::Place {
                    down: coord.down,
                    lane: coord.lane,
                    idx: coord.idx,
                    word: self.play_tiles[..].into(),
                    score: equity::Equity::ZERO,
                }
            }
            _ => return Err(USAGE.into()),
        };
        let held_walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &held_walk,
            &self.klv,
        );
        let state = &*self.exchange_checked(state, &play);
        let checked = (self.play_scorer).validate_play(board_snapshot, state, &play);
        let rack = &mut self.infer_scratch.tiles;
        rack.clear();
        rack.extend_from_slice(&state.current_player().rack);
        self.score_state = scratch;
        let play = checked?.unwrap_or(play);
        match &play {
            movegen::Play::Place { word, .. } => {
                let placed = word.iter().filter(|&&tile| tile != 0);
                let placed = placed.map(|&tile| ScorerOf::<K>::held_tile(tile));
                game_state::use_tiles(rack, placed)?;
            }
            movegen::Play::Exchange { tiles } => {
                game_state::use_tiles(rack, tiles.iter().copied())?;
            }
        }
        Ok(play)
    }

    // the question weighed to its end in one step, how far it has got said
    // each REPORT_EVERY (for ps); the pause flag (a job stopped, or Ctrl+C in
    // a file sourced) stops it where it is, its answer then not exact
    fn weigh_threats(
        &mut self,
        held: &mut HeldThreats<K::Moves>,
        listing: &Listing,
    ) -> error::Returns<()> {
        if self.pause.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(());
        }
        let tables = crate::threats::ThreatsTables {
            game_config: &held.rules,
            vocab: &held.vocab,
            no_leaves: &held.no_leaves,
        };
        if K::Moves::infers_by_rack() {
            return held.question.draw_racks(
                &tables,
                crate::threats::ThreatsDraw {
                    racks: usize::try_from(move_picker::DEFAULT_NUM_SIM_ITERS)?,
                    squares: listing.squares || listing.grid,
                    count: listing.count,
                    square: listing.square,
                    stop: Some(&self.pause),
                },
            );
        }
        let t0 = std::time::Instant::now();
        let now = || t0.elapsed().as_secs_f64() * 1000.0;
        let step = crate::threats::ThreatsStep {
            half: None,
            draws: false,
            deadline: None,
            stop: Some(&self.pause),
            every: Some(super::REPORT_EVERY.as_secs_f64() * 1000.0),
            weigh: true,
            count: None,
            square: None,
        };
        let how_far = &self.how_far;
        let mut told = |walked: f64, covered: f64| -> error::Returns<()> {
            let mut how_far = how_far.lock().map_err(|_| "a job failed")?;
            how_far.clear();
            write!(
                how_far,
                "{:.1}% of the plays listed, {:.1}% of the racks' chance counted",
                100.0 * walked,
                100.0 * covered
            )?;
            Ok(())
        };
        held.question.step(&tables, step, &now, &mut told)?;
        Ok(())
    }
}

// a threats question's answer as it stands, listed: whose plays and after
// what, how many racks and plays, the best play's expected score, the chance
// of a bingo, and how far it was weighed; then its plays, the best first, each
// with the chance the opponent's rack holds it; then, if asked, each square
// some play reaches, row by row, with its best score, the chance of a play
// there that scores it, the expected best score there, and the chance of any
// play there; then, if asked, the board with each empty square's chance of any
// play there in tenths, rounded down, its tiles as they are; each coordinate
// flipped if asked
fn write_answer<M: movegen::Moves>(
    held: &mut HeldThreats<M>,
    (listing, flipped): (&Listing, bool),
    out: &mut impl Write,
) -> error::Returns<()> {
    let dim = held.rules.board_layout().dim();
    let tables = crate::threats::ThreatsTables {
        game_config: &held.rules,
        vocab: &held.vocab,
        no_leaves: &held.no_leaves,
    };
    let step = crate::threats::ThreatsStep {
        half: None,
        draws: false,
        deadline: None,
        stop: None,
        every: None,
        weigh: false,
        count: listing.count,
        square: listing.square,
    };
    let answer = held
        .question
        .step(&tables, step, &|| 0.0, &mut |_, _| Ok(()))?;
    write!(
        out,
        "{}: ",
        coordinates::shown_text(held.of.clone(), flipped, dim)
    )?;
    // by rack, the plays are not counted
    if M::infers_by_rack() {
        let racks = text::plural(&answer.samples, "rack", "racks");
        write!(out, "{} {racks} drawn", answer.samples)?;
    } else {
        write!(
            out,
            "{} {}, {} {}",
            answer.racks,
            text::plural(&answer.racks, "rack", "racks"),
            answer.count,
            text::plural(&answer.count, "play", "plays")
        )?;
    }
    write!(out, ", expected best {:.2}", answer.expected_best)?;
    if let Some(bingo) = answer.bingo {
        write!(out, ", bingo {:.2}%", 100.0 * bingo)?;
    }
    if M::infers_by_rack() {
        writeln!(out)?;
    } else if answer.exact {
        writeln!(out, ", exact")?;
    } else {
        writeln!(
            out,
            ", stopped: {:.1}% of the plays listed, {:.1}% of the racks' chance counted, {} {} drawn",
            100.0 * answer.walked,
            100.0 * answer.covered,
            answer.samples,
            text::plural(&answer.samples, "rack", "racks")
        )?;
    }
    if answer.out_of_memory {
        writeln!(out, "part of the question did not fit in memory")?;
    }
    // three decimals, or by rack, where a chance may be far smaller, as many
    // as show three of its digits
    let decimals = |percent: f64| match M::infers_by_rack() && percent > 0.0 {
        true => (2.0 - percent.log10().floor()).max(3.0) as usize,
        false => 3,
    };
    let board_snapshot =
        &movegen::BoardSnapshot::new(&held.board, &held.rules, &held.vocab, &held.no_leaves);
    for (rank, play) in answer.plays.iter().enumerate() {
        let place = movegen::Play::Place {
            down: play.down,
            lane: play.lane,
            idx: play.idx,
            word: play.word.into(),
            score: play.score,
        };
        writeln!(
            out,
            "{:>3}. {:>7.*}% {}",
            rank + 1,
            decimals(100.0 * play.chance),
            100.0 * play.chance,
            coordinates::shown_text(
                coordinates::written(place.fmt(board_snapshot)?.to_string()),
                flipped,
                dim
            )
        )?;
    }
    if listing.squares {
        let cols = held.rules.board_layout().dim().cols as usize;
        for at in 0..held.board.len() {
            let Some(square) = answer.squares.get(at) else {
                continue;
            };
            if square.best == 0 {
                continue;
            }
            writeln!(
                out,
                "{} best {} chance {:.3}% expected {:.2} reach {:.3}%",
                coordinates::Square {
                    row: (at / cols) as i8,
                    col: (at % cols) as i8,
                    flipped
                },
                square.best,
                100.0 * square.chance,
                square.expected,
                100.0 * square.reach
            )?;
        }
    }
    if listing.grid {
        let layout = held.rules.board_layout();
        let cols = layout.dim().cols as usize;
        let squares = &answer.squares;
        let tenths = |row: i8, col: i8| {
            let reach = (squares.get(row as usize * cols + col as usize))
                .map_or(0.0, |square| square.reach);
            // a whole chance (or one rounded over it) shows as nine tenths
            TENTHS[((reach * 10.0) as usize).min(9)]
        };
        display::write_board_marking(
            out,
            held.rules.alphabet(),
            layout,
            &held.board,
            &tenths,
            flipped,
        )?;
    }
    Ok(())
}

// the digits of threats grid, a chance's tenths, each its own text
const TENTHS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session, small_bag_session};

    // a threats command's lines
    fn asked(session: &mut super::Session, line: &str) -> Vec<String> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let Ok(super::super::commands::Command::Analysis(
            super::super::commands::AnalysisCommand::Threats(asked),
        )) = super::super::commands::parse(&mut session.commands.lock().unwrap(), &words)
        else {
            panic!("not a threats command: {line}");
        };
        let mut out = Vec::new();
        session.threats_command(&asked, &mut out).unwrap();
        String::from_utf8(out)
            .unwrap()
            .lines()
            .map(String::from)
            .collect()
    }

    // AT played: player 2's threats on the board shown, then player 1's after
    // player 2's AT below it, weighed to the end; the last listed again, one
    // play of it; with squares, a row for each square some play reaches
    #[test]
    fn threats_list_the_opponents_plays_by_their_chance() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE", "play 8G AT", "rack AEETTAE"] {
            run(&mut session, line).unwrap();
        }
        assert!(run(&mut session, "threats show").is_err());
        let shown = asked(&mut session, "threats --count 10");
        assert!(shown[0].starts_with("player 2's threats: "), "{shown:?}");
        assert!(shown[0].ends_with(", exact"), "{shown:?}");
        assert!(shown.len() > 1 && shown.len() <= 11, "{shown:?}");
        let after = asked(&mut session, "threats 9G AT --count 3 --squares");
        assert!(
            after[0].starts_with("player 1's threats after 9G AT: "),
            "{after:?}"
        );
        assert!(after[0].ends_with(", exact"), "{after:?}");
        assert!(
            after[1].starts_with("  1. ") && after[3].starts_with("  3. "),
            "{after:?}"
        );
        assert!(
            after[4..].iter().all(|line| line.contains(" best ")),
            "{after:?}"
        );
        let again = asked(&mut session, "threats show --count 1");
        assert_eq!(again, after[..2]);
        assert!(run(&mut session, "threats 9G --count 1").is_err());
        assert_eq!(session.game.as_ref().unwrap().turns.len(), 1);
    }

    // with grid, the board under the plays, laid out as board shows it, each
    // empty square a digit (the chance of any play there in tenths), the tiles
    // as played; a square no play reaches a zero
    #[test]
    fn threats_grid_shows_each_squares_chance_on_the_board() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let shown = asked(&mut session, "threats --count 1 --grid");
        assert!(shown[0].ends_with(", exact"), "{shown:?}");
        let grid = &shown[2..];
        assert_eq!(grid.len(), 15 + 4, "{shown:?}");
        assert_eq!(grid[0], "   A B C D E F G H I J K L M N O", "{shown:?}");
        assert_eq!(grid[2], " 1|0 0 0 0 0 0 0 0 0 0 0 0 0 0 0|1", "{shown:?}");
        let row8 = &grid[9][3..32];
        assert_eq!(&row8[12..15], "A T", "{shown:?}");
        let cells = (0..15).map(|col| row8.as_bytes()[2 * col]);
        let digits = cells.filter(u8::is_ascii_digit).collect::<Vec<_>>();
        assert_eq!(digits.len(), 13, "{shown:?}");
        assert!(digits.iter().any(|&digit| digit != b'0'), "{shown:?}");
        assert_eq!(asked(&mut session, "threats show --count 1 --grid"), shown);
    }

    // the plays placing a tile on a square only; the tiles unseen as given
    // (four, so the opponent holds them all, every play certain); the opponent
    // known to hold an A, or keeping the leaves told
    #[test]
    fn threats_take_a_square_the_tiles_unseen_and_what_is_known() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        // each play listed, past its rank
        let plays = |lines: &[String]| {
            (lines[1..].iter())
                .map(|line| line.split_once(". ").unwrap().1.to_string())
                .collect::<Vec<_>>()
        };
        let all = plays(&asked(&mut session, "threats --count 1000000"));
        let through = plays(&asked(&mut session, "threats --square 8F --count 1000000"));
        assert!(
            !through.is_empty() && through.len() < all.len(),
            "{through:?}"
        );
        assert!(through.iter().all(|play| all.contains(play)), "{through:?}");
        let few = asked(&mut session, "threats --unseen AEET --count 10");
        assert!(few[0].contains(": 1 rack, "), "{few:?}");
        assert!(
            few[1..].iter().all(|line| line.contains(" 100.000% ")),
            "{few:?}"
        );
        let known = asked(&mut session, "threats --known A --count 10");
        assert!(known[0].ends_with(", exact"), "{known:?}");
        let kept = asked(&mut session, "threats --count 10 --kept E 1 A 1");
        assert!(kept[0].ends_with(", exact"), "{kept:?}");
        assert!(run(&mut session, "threats --square 99 --count 1").is_err());
    }

    // typed with a printer, threats and infer show each run as a job, what
    // they say said through the printer; threats show acts on the threats job
    #[test]
    fn threats_and_infer_show_run_as_jobs() {
        use super::super::tests::{job_after, run_typed, small_bag_printing};
        let (mut typed, said) = small_bag_printing();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut typed, line).unwrap();
        }
        let n = run_typed(&mut typed, "threats --count 2").unwrap();
        assert!(job_after(&mut typed, n).threats.is_some());
        assert!(typed.threats.is_none());
        let heard = |said: &std::sync::Mutex<Vec<String>>, start: &str| {
            (said.lock().unwrap().iter()).any(|text| text.starts_with(start))
        };
        assert!(heard(&said, "player 2's threats: "));
        assert_eq!(run_typed(&mut typed, "threats show --count 1"), Some(n));
        let m = run_typed(&mut typed, "infer show 2").unwrap();
        assert_ne!(m, n);
        job_after(&mut typed, m);
        assert!(heard(&said, "player 1's move 1: "));
    }

    // stopped before its end, the same question of the same position goes on
    // where it was, to the same exact answer as one never stopped; the same
    // words of another position ask it afresh
    #[test]
    fn threats_asked_again_go_on_where_they_were() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let whole = asked(&mut session, "threats --count 3");
        let pause = session.pause();
        pause.store(true, std::sync::atomic::Ordering::SeqCst);
        session.threats = None;
        let stopped = asked(&mut session, "threats --count 3");
        pause.store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(stopped[0].contains(", stopped: "), "{stopped:?}");
        // a question asked afresh says whose threats anew; one gone on with
        // keeps what it said
        session.threats.as_mut().unwrap().of.push_str(" (gone on)");
        let again = asked(&mut session, "threats --count 3");
        assert!(again[0].contains(" (gone on): "), "{again:?}");
        assert_eq!(again[1..], whole[1..]);
        run(&mut session, "play pass").unwrap();
        let other = asked(&mut session, "threats --count 3");
        assert!(other[0].starts_with("player 1's threats: "), "{other:?}");
    }

    // under woadwage rules, jumbled or not, threats weigh the plays of a few
    // tiles unseen, as under any rules, to the end
    #[test]
    fn threats_weigh_woadwage_plays() {
        for rules in ["preset woadwage-english", "preset jumbled-woadwage-english"] {
            let mut session = session();
            run(&mut session, rules).unwrap();
            let kwg = std::sync::Arc::new(super::super::tests::tiny_lexicon());
            session.use_kwg("tiny", kwg).unwrap();
            for line in ["new 7", "rack AETAETE", "play 8G AT"] {
                run(&mut session, line).unwrap();
            }
            let shown = asked(&mut session, "threats --count 3 --unseen AEETS");
            assert!(shown[0].ends_with(", exact"), "{shown:?}");
            assert_eq!(shown.len(), 4, "{shown:?}");
        }
    }
}
