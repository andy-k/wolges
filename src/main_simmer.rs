// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{
    error, game_config, game_kind::Words, klv, kwg, movegen, racks, simmer, simmer_driver,
};

// its counting allocator and --max-memory; its endgame watching goes unused
#[allow(dead_code)]
use wolges::endgame_watch;

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;
use wolges::game_args;

#[derive(clap::Parser)]
#[command(
    about = "simulate the built-in position, printing the leaderboard every 50 iterations",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(racks_build, "no-krt-build")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(
        long,
        value_name = "GB",
        default_value_t = 0.0,
        help = "keep the program within GB gigabytes (of 10^9 bytes), its word graph \
                included (0: no limit): the late graph is pruned only where it fits, else \
                the sim walks the whole lexicon, and a decision is refused where no room is \
                left"
    )]
    max_memory: f64,
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    // actually "NWL20"
    #[arg(long, help = "the word graph")]
    kwg: String,
    #[arg(long, help = "the leaves (- for none)")]
    klv: String,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "the rack table the leaves make (leave racks), read for each full rack in place of walking the leaves"
    )]
    racks: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make the rack table the leaves make (leave racks) from them at the start in place of reading one"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long,
        value_name = "PLIES",
        help = "a rollout whose bag is empty after its candidate searches the rest of its game \
                PLIES deep, counting the spread at the end the search finds (else it plays it \
                out by equity)"
    )]
    endgame_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        value_name = "TILES",
        requires = "endgame_plies",
        help = "search a rollout's endgame only where the bag holds at most TILES tiles at the \
                decision"
    )]
    endgame_bag: Option<usize>,
    #[arg(
        long,
        value_name = "MOVES",
        requires = "emptying_plies",
        help = "the player on turn in a rollout with at most a rack's worth of tiles in the bag \
                picks, of its MOVES best moves by equity, the one worth the most: a move that \
                empties the bag by what follows it searched, on a draw of the tiles it cannot \
                see, and any other by its equity (else the best by equity)"
    )]
    emptying_moves: Option<std::num::NonZeroUsize>,
    #[arg(
        long,
        value_name = "PLIES",
        requires = "emptying_moves",
        help = "how deep --emptying-moves searches what follows each move that empties the bag"
    )]
    emptying_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        help = wolges::streams::Seed::<wolges::simmer::DefaultRng>::help(
            "the simulation's seed, printed; random if omitted"
        )
    )]
    seed: Option<wolges::streams::Seed<wolges::simmer::DefaultRng>>,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let game_config = std::sync::Arc::new(cli.game.make_game_config()?);
    // of course this should be cached
    let klv = if cli.klv == "-" {
        klv::Klv::<kwg::Node24>::empty()?
    } else {
        klv::kbwg_from_bytes_alloc(wolges::whole_file::read_whole(&cli.klv)?)?
    };
    let klv = std::sync::Arc::new(match (&cli.racks, cli.racks_build) {
        (Some(path), _) => {
            let krt = wolges::whole_file::read_whole(path)?;
            racks::RackTable::check_krt(&krt, game_config.alphabet().len())
                .map_err(|e| format!("{}: {e}", error::ShellWord(path)))?;
            let table = racks::RackTable::from_krt(&klv, &krt);
            klv.with_racks(table)
        }
        (None, true) => {
            let table = racks::RackTable::from_klv(&klv, &game_config, 1)?;
            klv.with_racks(table)
        }
        (None, false) => klv,
    });
    game_config.check_klv(&klv)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(&cli.kwg)?,
        cli.kbwg,
    )?);
    refuse_a_wider_graph(&kwg, &game_config, &cli.kwg)?;
    // the graph these rules generate on, made of it if it is of another kind
    let kwg = movegen::graph_for_rules(&game_config, &kwg)?;
    Ok(simmer_driver::run::<Words, false>(
        &game_config,
        &kwg,
        &klv,
        // https://github.com/domino14/macondo/issues/43
        &simmer_driver::Position {
            fen: "C14/O2TOY9/mIRADOR8/F4DAB2PUGH1/I5GOOEY3V/T4XI2MALTHA/14N/6GUM3OWN/7PEW2DOE/9EF1DOR/2KUNA1J1BEVELS/3TURRETs2S2/7A4T2/7N7/7S7",
            rack: "EEEIILZ",
            scores: &[336000, 298000],
        },
        simmer_driver::Options {
            seed: cli.seed,
            lean: cli.lean,
            memory: endgame_watch::memory_limit(cli.max_memory)?,
            endgame_search: (cli.endgame_plies).map(|plies| simmer::EndgameSearch {
                plies,
                most_in_bag: cli.endgame_bag,
            }),
            emptying_search: (cli.emptying_moves.zip(cli.emptying_plies))
                .map(|(moves, plies)| simmer::EmptyingSearch { moves, plies }),
        },
    )?)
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

#[cfg(test)]
mod tests {
    #[test]
    #[inline]
    fn the_command_line_is_sound() {
        <super::Cli as clap::CommandFactory>::command().debug_assert();
    }
}
