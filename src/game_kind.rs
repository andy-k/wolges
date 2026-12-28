// Copyright (C) 2020-2027 Andy Kurnia.

use super::{
    alphabet, endgame, error, game_args, game_config, hooks, kwg, movegen, simmer, woadwage,
};

// a kind of game, as the shell and siu take it: its moves, and what its text
// says otherwise than another's
pub trait GameKind: Send + Sync + 'static {
    type Moves: movegen::Moves;

    // the program, and the build of it
    const PROGRAM: &'static str;
    const VERSION: &'static str;

    // whether its moves are of a word graph, which the kwg command reads
    const TAKES_GRAPH: bool;

    // what a line of tiles is called, and what is said of invalid ones
    const LINE: &'static str;

    // whether a list of a few moves takes as long as one of every move, so
    // that a move is ranked among them all at once
    const LISTS_AT_ONCE: bool = false;
    const TILE: &'static str; // what may go on a square beside a tile
    const INVALID: &'static str;

    // the marks of hooks --grid, none of them a tile's: an empty square where
    // a line is made across only, down only, both, and neither
    const HOOK_MARKS: [&'static str; 4];

    // the commands of the shell it lacks, and the rows of help it words its
    // own way: a row's command, then the command and the text in its place, no
    // command for no row
    const LACKS: &'static [&'static str];
    const HELP: &'static [(&'static str, &'static str, &'static str)];

    // the shell's commands, with what it reads otherwise
    fn commands(commands: clap::Command) -> clap::Command {
        commands
    }

    // every line of tiles a play makes, its own first, and whether each is
    // valid
    fn each_line<N: kwg::Node, L: kwg::Node>(
        scorer: &mut <Self::Moves as movegen::Moves>::Scorer,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
        found: impl FnMut(&[u8], bool),
    );

    // how the rules take a line of tiles: the length of the first part of each
    // way it reads, its whole length where it is one line; none if invalid
    fn readings(
        graph: &kwg::Kwg<kwg::Node24>,
        game_config: &game_config::GameConfig,
        tiles: &[u8],
    ) -> Vec<usize>;

    fn hooks_into<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        hooks: &mut Vec<hooks::Hook>,
    );

    // how many of each kind these tiles are, as the board says it of the
    // unseen
    fn write_kinds(
        out: &mut impl std::fmt::Write,
        alphabet: &alphabet::Alphabet,
        tiles: &[u8],
    ) -> std::fmt::Result;

    // the rules a program's options make of the ones given
    fn rules(
        options: &game_args::GameArgs,
        given: &game_config::GameConfig,
    ) -> error::Returns<game_config::GameConfig>;
}

// the arms of the searches that a game's moves run on, by endgame::Arm
pub trait Arms<M: movegen::Moves>:
    endgame::ArmPool + simmer::DefaultSlot<M, Slot: Send + 'static>
{
}

impl<M, A> Arms<M> for A
where
    M: movegen::Moves,
    A: endgame::ArmPool + simmer::DefaultSlot<M, Slot: Send + 'static>,
{
}

pub type ScorerOf<K> = <<K as GameKind>::Moves as movegen::Moves>::Scorer;

// words, by the generator that a program is built with
pub struct Words<M = movegen::KurniaMoveGenerator>(std::marker::PhantomData<fn() -> M>);

impl<G: movegen::LaneBits + 'static, const JUMPS: bool, const ANY_SIDE: bool> GameKind
    for Words<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>>
{
    type Moves = movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>;

    const PROGRAM: &'static str = "wolges";
    const VERSION: &'static str = crate::VERSION;
    const TAKES_GRAPH: bool = true;
    const LINE: &'static str = "word";
    const TILE: &'static str = "letter";
    const INVALID: &'static str = "not in the lexicon";
    const HOOK_MARKS: [&'static str; 4] = ["-", "|", "+", "."];
    const LACKS: &'static [&'static str] = &[];
    const HELP: &'static [(&'static str, &'static str, &'static str)] = &[];

    #[inline(always)]
    fn each_line<N: kwg::Node, L: kwg::Node>(
        scorer: &mut ScorerOf<Self>,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
        found: impl FnMut(&[u8], bool),
    ) {
        scorer.find_words(board_snapshot, play, found);
    }

    fn readings(
        graph: &kwg::Kwg<kwg::Node24>,
        game_config: &game_config::GameConfig,
        tiles: &[u8],
    ) -> Vec<usize> {
        let rules = game_config.game_rules();
        let readings = match rules {
            game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                woadwage::partitionings(graph, tiles)
            }
            game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                woadwage::jumbled_partitionings(graph, tiles)
            }
        };
        // one-word rules take the word whole only
        let one_word = matches!(
            rules,
            game_config::GameRules::Classic | game_config::GameRules::Jumbled
        );
        (readings.into_iter())
            .filter(|&first| !one_word || first == tiles.len())
            .collect()
    }

    fn hooks_into<N: kwg::Node, L: kwg::Node>(
        moves: &mut Self::Moves,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        hooks: &mut Vec<hooks::Hook>,
    ) {
        hooks::hooks_into(moves, board_snapshot, hooks);
    }

    fn write_kinds(
        out: &mut impl std::fmt::Write,
        alphabet: &alphabet::Alphabet,
        tiles: &[u8],
    ) -> std::fmt::Result {
        let (vowels, consonants, blanks) = vowels_consonants_blanks(alphabet, tiles);
        write!(
            out,
            "vowels {vowels}, consonants {consonants}, blanks {blanks}"
        )
    }

    fn rules(
        options: &game_args::GameArgs,
        given: &game_config::GameConfig,
    ) -> error::Returns<game_config::GameConfig> {
        options.make_game_config_on(Some(given))
    }
}

// how many of the tiles are vowels, consonants, and blanks, by the alphabet's
// marks (a blank is neither)
pub(crate) fn vowels_consonants_blanks(
    alphabet: &alphabet::Alphabet,
    tiles: &[u8],
) -> (usize, usize, usize) {
    let blanks = tiles.iter().filter(|&&tile| tile == 0).count();
    let vowels = tiles
        .iter()
        .filter(|&&tile| tile != 0 && alphabet.is_vowel(tile))
        .count();
    (vowels, tiles.len() - vowels - blanks, blanks)
}
