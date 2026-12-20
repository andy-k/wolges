// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::io::Write;
use wolges::{
    display, equity, error, game_config, game_state, kibitzer, klv, kwg, move_filter, move_picker,
    movegen, play_scorer, text,
};

mod game_args;

// tile numbering follows alphabet order (not necessarily unicode order).
// rack: array of numbers. 0 for blank, 1 for A.
// board: 2D array of numbers. 0 for empty, 1 for A, -1 for blank-as-A.
// count: maximum number of moves returned.
// (note: equal moves are not stably sorted;
//  different counts may tie-break the last move differently.)
#[derive(serde::Deserialize)]
struct Question {
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
    #[serde(rename = "count")]
    max_gen: usize,
}

// the built-in question is on a super board.
#[derive(clap::Parser)]
#[command(
    about = "generate the built-in question's moves and print them, then as json",
    version = wolges::VERSION,
    mut_arg("preset", |preset| preset.default_value("super-english"))
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, default_value = "lexbin/CSW24.kwg", help = "the word graph")]
    kwg: String,
    #[arg(
        long,
        default_value = "lexbin/super-CSW24.klv2",
        help = "the leaves (- for none)"
    )]
    klv: String,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let game_config = std::sync::Arc::new(cli.game.make_game_config()?);
    // of course this should be cached
    let klv = std::sync::Arc::new(if cli.klv == "-" {
        klv::Klv::<kwg::Node24>::empty()?
    } else {
        klv::kbwg_from_bytes_alloc(wolges::whole_file::read_whole(&cli.klv)?)?
    });
    game_config.check_klv(&klv)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(&cli.kwg)?,
        cli.kbwg,
    )?);
    refuse_a_wider_graph(&kwg, &game_config, &cli.kwg)?;
    // the graph these rules generate on, made of it if it is of another kind
    let kwg = movegen::graph_for_rules(&game_config, &kwg)?;
    Ok(answer(&kwg, &klv, &game_config, cli.lean)?)
}

#[inline]
fn refuse_a_wider_graph<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    game_config: &game_config::GameConfig,
    kwg_path: &str,
) -> error::Returns<()> {
    let alphabet_len = game_config.alphabet().len();
    if kwg.fits_alphabet(alphabet_len) {
        return Ok(());
    }
    wolges::return_error!(format!(
        "{} has tiles past this game's {alphabet_len}",
        error::ShellWord(kwg_path),
    ));
}

#[inline]
fn score_the_question(players: &mut [game_state::GamePlayer]) {
    for (player, score) in players.iter_mut().zip([16, 44]) {
        player.score = equity::Points::new(score).scaled();
    }
}

#[inline(always)]
fn answer<N: kwg::Node + Send + Sync + 'static>(
    kwg: &std::sync::Arc<kwg::Kwg<N>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    lean: bool,
) -> error::Returns<()> {
    let data = r#"
      {
        "actual_lexicon": "CSW19",
        "lexicon": "CSW24",
        "xrack": [ 1, 3, 10, 16, 17, 18, 19 ],
        "xboard": [
          [  0,  0,  0,  0,  0,  0,  0, 18,  0,  0,  0,  8, 15, 12,  4 ],
          [  0,  0,  0,  0,  9,  4,  5,  1, 20,  9, 22, -5,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  9,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0, 23,  0, 14,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  9,  0,  4,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0, 26,  0,  1,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  5,  0, 20,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  4, 15, 13,  9, 14,  5,  5,  0,  0,  0,  0,  0,  0,  0 ],
          [  7,  1,  2, 25,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0, 23, 15,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ]
        ],
        "rack": [ 3, 4, 5, 12, 13, 15, 15 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0, 26,  1,  7,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  1, 11,  5,  5,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ]
        ],
        "count": 15
      }
    "#;
    let _ = data;
    let data = r#"
      {
          "source": "https://woogles.io/game/CHWqqBC7?turn=11",
          "rack": [1, 2, 3, 7, 7, 17, 22],
          "board": [
            [0, 0, 0, 0, 0, 0, 0, 8,15,22, 5, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,18, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0,26, 5, 1,12, 0, 0, 0],
            [0, 0, 0, 3, 1,12, 9,16, 5,18,19, 0, 0, 0, 0],
            [0, 0, 0, 0,20, 9,14, 0, 0, 0, 9, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0,16,15, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0,15, 6, 0,21,14, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0,23, 5,12,20, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

          ],
          "actual_lexicon": "CSW21",
          "lexicon": "CSW24",
          "actual_leave": "CSW21",
          "leave": "CSW24",
          "rules": "CrosswordGame",
          "count": 150000
      }
    "#;
    let _ = data;
    let data = r#"
      {
          "source": "https://woogles.io/game/4jUemdhr?turn=106",
          "rack": [2, 3, 5, 12, 14, 16, 19],
          "board": [
 [0, 1, 18, 0, 15, 14, 25, 0, 4, 9, 0, 8, 15, 0, 16, 8, 15, 0, 1, 20, 0],
 [0, 0, 5, 0, 0, 1, 0, 0, 0, 20, 0, 15, 0, 0, 0, 0, 22, 0, 12, 0, 0],
 [0, 0, 9, 0, 0, 15, 21, 20, 4, 1, 20, 5, 4, 0, 0, 7, 5, 14, 20, 0, 0],
 [0, 0, 14, 1, 26, 9, 0, 0, 0, 0, 21, 0, 0, 14, 0, 0, 18, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 14, 6, 9, 18, 13, 19, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 0, 0, 24, 9, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 1, 23, 0, 0, -26, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 24, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 9, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 23, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 11, 5, 19, 8, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 19, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 15, 2, 15, 5, 0, 5, 0, 0, 0, 0, 0, 0, 25, 0, 0, 0, 0],
 [0, 0, 1, 13, 9, 0, 0, 13, 5, 18, 12, 19, 0, 0, 7, 0, 5, 18, 18, 0, 0],
 [0, 0, 7, 0, 12, 15, 0, 0, 18, 0, 0, 15, 18, 7, 5, 1, 20, 0, 1, 0, 0],
 [0, 0, 1, 0, 0, 15, 0, 0, 5, 0, 0, -16, 0, 0, -5, 0, 0, 0, 9, 0, 0],
 [0, 1, 18, 0, 15, 14, 25, 0, 4, 9, 0, 8, 15, 0, 16, 8, 15, 0, 1, 20, 0]

          ],
          "actual_lexicon": "super-CSW21",
          "lexicon": "super-CSW24",
          "count": 15
      }
    "#;
    /*
      .AR.ONY.DI.HO.PHO.AT.
      ..E..A...T.O....V.L..
      ..I..OUTDATED..GENT..
      ..NAZI....U..N..R....
      ..........INFIRMS....
      ..........N..XI......
      .........JAW..z......
      ...........EX........
      ...........DI........
      ...........G.........
      ..........WE.........
      .........KESH........
      ..........N.I........
      .........ST..........
      .........A...........
      .........V...........
      ....OBOE.E......Y....
      ..AMI..MERLS..G.ERR..
      ..G.LO..R..ORGEAT.A..
      ..A..O..E..p..e...I..
      .AR.ONY.DI.HO.PHO.AT.
    */
    let question = serde_json::from_str::<Question>(data)?;

    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::try_from_rng(&mut rand::rngs::SysRng)?;
    let mut game_state = game_state::GameState::new(game_config);
    // temp hardcode
    score_the_question(&mut game_state.players);

    let mut kibitzer = kibitzer::Kibitzer::new();
    kibitzer.prepare(game_config, &question.rack, &question.board_tiles)?;

    display::print_board(
        game_config.alphabet(),
        game_config.board_layout(),
        &kibitzer.board_tiles,
    )?;

    let vocab = movegen::Vocab::new(
        game_config,
        kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    let mut move_filter = move_filter::GenMoves::Unfiltered;
    let mut move_picker = move_picker::MovePicker::Simmer(Box::new(move_picker::Simmer::new(
        game_config,
        &vocab,
        klv,
        move_picker::SimmerParams {
            num_sim_iters: move_picker::DEFAULT_NUM_SIM_ITERS,
            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
            sim_threads: 1,
            win_pct_table: None,
            quiet: false,
            memory: None,
            positional: None,
            dynamic_root: None,
            turn_time: None,
            endgame_search: None,
            emptying_search: None,
            exact_emptying: false,
            to_win: false,
            infer_leaves: None,
        },
    )?));
    game_state
        .board_tiles
        .copy_from_slice(&kibitzer.board_tiles);

    // put the bag and shuffle it
    game_state.bag.set_from_iter(
        (0u8..)
            .zip(kibitzer.available_tally.iter())
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
    );
    game_state.bag.shuffle(&mut rng);

    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let board_snapshot =
        &movegen::BoardSnapshot::new(&kibitzer.board_tiles, game_config, &vocab, klv);

    if false {
        for &tile in &question.rack {
            game_state.players[0].rack.push(tile);
        }
        move_picker.pick_a_move(
            &mut move_filter,
            &mut move_generator,
            board_snapshot,
            &game_state,
            &game_state.current_player().rack,
        )?;
        let plays = &move_generator.plays;
        writeln!(
            std::io::stdout(),
            "found {} {}",
            plays.len(),
            text::plural(&plays.len(), "move", "moves")
        )?;
        for play in plays.iter() {
            writeln!(
                std::io::stdout(),
                "{:>8} {}",
                play.equity,
                play.play.fmt(board_snapshot)?
            )?;
        }
    }

    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot,
        rack: &question.rack,
        max_gen: question.max_gen,
        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    })?;
    let plays = &move_generator.plays;

    writeln!(
        std::io::stdout(),
        "found {} {}",
        plays.len(),
        text::plural(&plays.len(), "move", "moves")
    )?;
    let mut ps = play_scorer::PlayScorer::new();
    for play in plays.iter() {
        writeln!(
            std::io::stdout(),
            "{:>8} {}",
            play.equity,
            play.play.fmt(board_snapshot)?
        )?;

        let movegen_score = match &play.play {
            movegen::Play::Exchange { .. } => 0,
            movegen::Play::Place { score, .. } => score.raw(),
        };
        let recounted_score = ps.compute_score(board_snapshot, &play.play);
        if movegen_score != recounted_score {
            writeln!(
                std::io::stdout(),
                "{} should score {} instead of {}!",
                play.play.fmt(board_snapshot)?,
                recounted_score,
                movegen_score
            )?;
        }
    }

    let ret = moves_json(plays)?;
    writeln!(std::io::stdout(), "{ret}")?;
    writeln!(std::io::stdout(), "{}", serde_json::to_string_pretty(&ret)?)?;

    Ok(())
}

#[inline]
fn moves_json(plays: &[movegen::ValuedMove]) -> error::Returns<serde_json::Value> {
    let result = plays
        .iter()
        .map(|x| x.into())
        .collect::<Vec<kibitzer::JsonPlayWithEquity>>();
    Ok(serde_json::to_value(result)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wolges::build;

    #[test]
    fn a_one_player_question_is_answered() {
        let game_config::GameConfig::Static(rules) = game_config::make_super_english_game_config();
        let game_config = std::sync::Arc::new(game_config::GameConfig::Static(
            game_config::StaticGameConfig {
                num_players: 1,
                ..rules
            },
        ));
        let mut words: Vec<wolges::bites::Bites> = vec![[1u8, 20][..].into(), [20u8, 1][..].into()];
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = std::sync::Arc::new(klv::Klv::<kwg::Node24>::empty().unwrap());
        answer(&kwg, &klv, &game_config, false).unwrap();
    }

    #[test]
    fn one_player_takes_the_first_score() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        score_the_question(&mut game_state.players[..1]);
        assert_eq!(
            game_state.players[0].score,
            equity::Points::new(16).scaled()
        );
    }

    #[test]
    fn each_move_object_keeps_its_keys() {
        const LETTERS: [u8; 3] = [1, 5, 20]; // A, E, T
        let mut words = Vec::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
            }
        }
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let game_config = game_config::make_english_game_config();
        let vocab =
            wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)
                .unwrap();
        let board_tiles = vec![
            0u8;
            game_config.board_layout().dim().rows as usize
                * game_config.board_layout().dim().cols as usize
        ];
        let board_snapshot = &movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot,
                rack: &[1, 5, 20, 1, 5, 20, 1],
                max_gen: usize::MAX,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let ret = moves_json(&move_generator.plays).unwrap();
        let moves = ret.as_array().unwrap();
        let mut seen = [false; 2];
        for one in moves {
            let mut keys = one.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
            keys.sort_unstable();
            match one["action"].as_str().unwrap() {
                "play" => {
                    seen[0] = true;
                    assert_eq!(
                        keys,
                        ["action", "down", "equity", "idx", "lane", "score", "word"]
                    );
                }
                "exchange" => {
                    seen[1] = true;
                    assert_eq!(keys, ["action", "equity", "tiles"]);
                }
                other => panic!("unknown action {other}"),
            }
        }
        assert_eq!(seen, [true, true]);
    }
}
