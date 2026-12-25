// Copyright (C) 2020-2026 Andy Kurnia.

use std::io::Write;
use wolges::{error, game_config, kibitzer, klv, kwg, movegen};

use wolges::game_args;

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

#[derive(clap::Parser)]
#[command(
    about = "generate the question's moves and print them as json",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(value_name = "QUESTION", help = "the question as json (- for stdin)")]
    question: String,
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, help = "the word graph")]
    kwg: String,
    #[arg(long, help = "the leaves (- for none)")]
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
    let question = serde_json::from_str::<Question>(&if cli.question == "-" {
        std::io::read_to_string(std::io::stdin())?
    } else {
        std::fs::read_to_string(&cli.question)?
    })?;
    let ret = answer(&kwg, &klv, &game_config, cli.lean, &question)?;
    writeln!(std::io::stdout(), "{ret}")?;
    Ok(())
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

#[inline(always)]
fn answer<N: kwg::Node + Send + Sync + 'static>(
    kwg: &std::sync::Arc<kwg::Kwg<N>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    lean: bool,
    question: &Question,
) -> error::Returns<serde_json::Value> {
    let mut kibitzer = kibitzer::Kibitzer::new();
    kibitzer.prepare(game_config, &question.rack, &question.board_tiles)?;

    let vocab = movegen::Vocab::new(
        game_config,
        kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let board_snapshot =
        &movegen::BoardSnapshot::new(&kibitzer.board_tiles, game_config, &vocab, klv);
    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot,
        rack: &question.rack,
        max_gen: question.max_gen,
        num_exchanges_by_this_player: 0,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    })?;
    moves_json(&move_generator.plays)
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
    fn a_question_is_answered() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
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
        let dim = game_config.board_layout().dim();
        let question = Question {
            rack: vec![1, 20],
            board_tiles: vec![vec![0; dim.cols as usize]; dim.rows as usize],
            max_gen: usize::MAX,
        };
        answer(&kwg, &klv, &game_config, false, &question).unwrap();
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
