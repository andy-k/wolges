// Copyright (C) 2020-2027 Andy Kurnia.

use std::io::Write as _;
use wolges::{alphabet, display, error, fash, game_config, klv, kwg, movegen, return_error, text};

use wolges::game_args;

const LEXICON_LINES: usize = 2;

static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// support "-" to mean stdout.
#[inline]
fn use_writer(filename: &str) {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn make_writer(filename: &str) -> std::io::Result<wolges::whole_file::Output> {
    use_writer(filename);
    wolges::whole_file::Output::create(filename)
}

// bytes written whole to filename, as make_writer writes
#[inline]
fn write_out(filename: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut out = make_writer(filename)?;
    std::io::Write::write_all(&mut out, bytes)?;
    out.done()
}

enum StdoutOrStderr {
    Out(std::io::Stdout),
    Err(std::io::Stderr),
}

impl std::io::Write for StdoutOrStderr {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Out(out) => out.write(buf),
            Self::Err(err) => err.write(buf),
        }
    }

    #[inline]
    fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) -> std::io::Result<()> {
        match self {
            Self::Out(out) => out.write_fmt(args),
            Self::Err(err) => err.write_fmt(args),
        }
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Out(out) => out.flush(),
            Self::Err(err) => err.flush(),
        }
    }
}

// when using "-" as output filename, print things to stderr.
#[inline]
fn stdout_or_stderr() -> StdoutOrStderr {
    if USED_STDOUT.load(std::sync::atomic::Ordering::Relaxed) {
        StdoutOrStderr::Err(std::io::stderr())
    } else {
        StdoutOrStderr::Out(std::io::stdout())
    }
}

struct TestCase {
    fen: &'static str,
    rack: &'static str,
    max_gen: usize,
    pass_policy: movegen::PassPolicy,
    num_exchanges_by_this_player: i16,
}

static TEST_CASES: &[TestCase] = &[
    TestCase {
        fen: "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15",
        rack: "AEINRST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15",
        rack: "?SATIRE",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4QUIRKY5/15/15/15/15/15/15/15",
        rack: "AEIOULD",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "MOOORRT",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "?STLING",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/4I10/4N10/4E10/15/15/15/15",
        rack: "ABCDEFG",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/7F7/7ALOW4/7N7/15/15/15/15/15/15",
        rack: "RETINAS",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "UUVVIIQ",
        max_gen: 30,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/4I10/4N10/4E10/15/15/15/15",
        rack: "CS",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::AsACandidate,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "??",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "MOOORRT",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7",
        rack: "ST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7",
        rack: "OO",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7",
        rack: "OO",
        max_gen: 100,
        pass_policy: movegen::PassPolicy::AsACandidate,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "5MOZ6S/2FIREPOTS4p/2Y2UTA1HWAN1E/DAK8L2C/OWE1BIB4E2I/CADGE6U1PA/I4DOGY2R1aT/L2GLORIA1LOVIE/E1XI1TAED2N1N1/RAI8S1T1/13I1/13E1/13R1/15/15",
        rack: "VUAENRU",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "5MOZ6S/2FIREPOTS4p/2Y2UTA1HWAN1E/DAK8L2C/OWE1BIB4E2I/CADGE6U1PA/I4DOGY2R1aT/L2GLORIA1LOVIE/E1XI1TAED2N1N1/RAI8S1T1/13I1/13E1/13R1/15/15",
        rack: "V",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "13V1/13I1/10YEGGS/7PHLOX2U/6GROAN3A/J3OWIE6B/ENNUI2B2A3L/T6UT1N1M1E/E6YO1O1A2/8R1DUI2/7SI1i1D1L/7HI1Z1h1E/1PLECTRA2E1O1A/7WARRIORS/7N4D1E",
        rack: "AEINOST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: i16::MAX, // skip exchanges (small bag)
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "ABCDEFGHIJKLMNOPQRSTU", // too many leaves to keep as a table
        max_gen: 5,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: i16::MAX, // no exchanges for threats
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/15/15/15/15/15/15/15",
        rack: "??",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4QUIRKY5/15/15/15/15/15/15/15",
        rack: "??AEIRS",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7",
        rack: "??ST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "5MOZ6S/2FIREPOTS4p/2Y2UTA1HWAN1E/DAK8L2C/OWE1BIB4E2I/CADGE6U1PA/I4DOGY2R1aT/L2GLORIA1LOVIE/E1XI1TAED2N1N1/RAI8S1T1/13I1/13E1/13R1/15/15",
        rack: "??EEDNR",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "13V1/13I1/10YEGGS/7PHLOX2U/6GROAN3A/J3OWIE6B/ENNUI2B2A3L/T6UT1N1M1E/E6YO1O1A2/8R1DUI2/7SI1i1D1L/7HI1Z1h1E/1PLECTRA2E1O1A/7WARRIORS/7N4D1E",
        rack: "??OO",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: i16::MAX,
    },
    TestCase {
        fen: "15/15/15/15/15/15/7F7/7ALOW4/7N7/15/15/15/15/15/15",
        rack: "??QZJX",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15",
        rack: "??AEINR",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4WORD7/4I10/4N10/4E10/15/15/15/15",
        rack: "?AEIRST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "5MOZ6S/2FIREPOTS4p/2Y2UTA1HWAN1E/DAK8L2C/OWE1BIB4E2I/CADGE6U1PA/I4DOGY2R1aT/L2GLORIA1LOVIE/E1XI1TAED2N1N1/RAI8S1T1/13I1/13E1/13R1/15/15",
        rack: "AEINRST",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7",
        rack: "?",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
    TestCase {
        fen: "15/15/15/15/15/15/15/4QUIRKY5/15/15/15/15/15/15/15",
        rack: "??",
        max_gen: 15,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        num_exchanges_by_this_player: 0,
    },
];

#[inline(always)]
fn lexicon_line(out: &mut String, what: &str, bytes: &[u8]) {
    use std::fmt::Write;
    use std::hash::Hasher;
    let mut hasher = fash::MyHasher::default();
    hasher.write(bytes);
    writeln!(
        out,
        "=== lexicon: {what} {} {}, hash {:016x} ===",
        bytes.len(),
        text::plural(&bytes.len(), "byte", "bytes"),
        hasher.finish()
    )
    .unwrap();
}

#[inline(always)]
fn parse_rack(
    reader: &alphabet::AlphabetReader,
    rack_str: &str,
    rack: &mut Vec<u8>,
) -> error::Returns<()> {
    let sb = rack_str.as_bytes();
    rack.clear();
    let mut ix = 0;
    while ix < sb.len() {
        if let Some((tile, next_ix)) = reader.next_tile(sb, ix) {
            rack.push(tile);
            ix = next_ix;
        } else {
            return_error!(format!(
                "unrecognized tile at position {ix} in rack {rack_str}",
                rack_str = error::Quoted(&rack_str)
            ));
        }
    }
    Ok(())
}

#[derive(clap::Args)]
struct Files {
    #[arg(help = "the word graph")]
    kwg: String,
    #[arg(help = "the leaves")]
    klv: String,
    #[arg(help = "the baseline")]
    baseline: String,
}

#[derive(clap::Subcommand)]
enum Task {
    #[command(
        about = "generate every case's moves on every arm, every way, and compare them with the baseline"
    )]
    Check(Files),
    #[command(
        about = "generate every case's moves on every arm, every way, and write them as the baseline"
    )]
    Write(Files),
}

#[derive(clap::Parser)]
#[command(
    about = "generate moves for fixed positions and check them against a baseline",
    arg_required_else_help = true
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[command(subcommand)]
    task: Task,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let (check_mode, files) = match &cli.task {
        Task::Check(files) => (true, files),
        Task::Write(files) => (false, files),
    };
    let kwg_bytes = wolges::whole_file::read_whole(&files.kwg)?;
    let klv_bytes = wolges::whole_file::read_whole(&files.klv)?;
    let klv = klv::kbwg_from_bytes_alloc(klv_bytes.clone())?;
    let game_config = cli.game.make_game_config()?;
    game_config.check_klv(&klv)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.clone(), cli.kbwg)?);
    Ok(run(
        &kwg,
        &klv,
        &game_config,
        check_mode,
        files,
        &kwg_bytes,
        &klv_bytes,
    )?)
}

#[inline(always)]
fn run(
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: &klv::Klv<kwg::Node24>,
    game_config: &game_config::GameConfig,
    check_mode: bool,
    files: &Files,
    kwg_bytes: &[u8],
    klv_bytes: &[u8],
) -> error::Returns<()> {
    use std::fmt::Write;
    let alphabet_len = game_config.alphabet().len();
    if !kwg.fits_alphabet(alphabet_len) {
        return_error!(format!(
            "{} has tiles past this game's {alphabet_len}",
            wolges::error::ShellWord(&files.kwg)
        ));
    }
    // the graph these rules generate on, made of it if it is of another kind
    let kwg = &movegen::graph_for_rules(game_config, kwg)?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();

    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);

    let baseline = if check_mode {
        Some(std::fs::read_to_string(&files.baseline)?)
    } else {
        use_writer(&files.baseline);
        None
    };

    let mut output = String::new();
    lexicon_line(&mut output, "kwg", kwg_bytes);
    lexicon_line(&mut output, "klv", klv_bytes);
    let mut total_moves = 0usize;

    let anagrams = wolges::anagrams::Anagrams::build_for_config(kwg, game_config)?
        .ok_or("this alphabet does not lay out a key")?;
    let rack_lengths = wolges::anagrams::RackLengths::build_for_config(kwg, game_config)?
        .ok_or("this alphabet does not lay out a key")?;
    let detected =
        std::sync::Arc::new(wolges::anagrams::ArmTables::build(kwg, game_config, false)?);
    let vocab = movegen::Vocab::new(game_config, kwg, movegen::Tables::None)?;
    let lean_vocab = movegen::Vocab::bare(kwg);
    let layout = vocab.with_tables(Some(std::sync::Arc::new(
        wolges::anagrams::ArmTables::Anagrams(anagrams),
    )));
    let rack_vocab = lean_vocab.with_tables(Some(std::sync::Arc::new(
        wolges::anagrams::ArmTables::RackLengths(rack_lengths),
    )));
    let every_arm = [
        ("detected", &vocab.with_tables(Some(detected)), true),
        ("layout", &layout, true),
        ("lean", &rack_vocab, false),
        ("lean bare", &lean_vocab, false),
    ];
    let mut disagreements = 0usize;
    let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let (mut rack, mut lean, mut list, mut line) =
        (Vec::new(), String::new(), String::new(), String::new());
    let mut differs = Vec::new();
    for (case_idx, case) in TEST_CASES.iter().enumerate() {
        let board_tiles = fen_parser.parse(case.fen)?;
        parse_rack(&reader, case.rack, &mut rack)?;

        lean.clear();
        for (arm, table) in [(" lean", None), ("", Some(&layout))] {
            let board_snapshot = movegen::BoardSnapshot::new(
                board_tiles,
                game_config,
                table.unwrap_or(&rack_vocab),
                klv,
            );
            let params = movegen::GenMovesParams {
                board_snapshot: &board_snapshot,
                rack: &rack,
                max_gen: case.max_gen,
                num_exchanges_by_this_player: case.num_exchanges_by_this_player,
                pass_policy: case.pass_policy.clone(),
                dynamic_leaves: None,
            };

            if table.is_some() {
                move_generator.gen_moves_unfiltered(&params)?;
            } else {
                move_generator.gen_moves_unfiltered_lean(&params)?;
            }

            list.clear();
            for play in move_generator.plays.iter() {
                writeln!(
                    list,
                    "  {:.3} {}",
                    play.equity,
                    play.play.fmt(&board_snapshot)?
                )
                .unwrap();
            }
            writeln!(
                stdout_or_stderr(),
                "Case {case_idx}{arm}: {} {}",
                move_generator.plays.len(),
                text::plural(&move_generator.plays.len(), "move", "moves")
            )?;
            total_moves += move_generator.plays.len();
            if table.is_none() {
                std::mem::swap(&mut lean, &mut list);
            } else if list != lean {
                writeln!(
                    stdout_or_stderr(),
                    "Case {case_idx}: the arms generate different plays"
                )?;
                disagreements += 1;
            }
        }
        let every_way = match game_config.game_rules() {
            game_config::GameRules::Classic | game_config::GameRules::Woadwage => true,
            game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => false,
        } || rack.len() <= game_config.rack_size() as usize;
        if !every_way {
            writeln!(
                stdout_or_stderr(),
                "Case {case_idx}: not asked every way: under jumbled rules every arrangement of {} {}, past a rack's {}, is a play",
                rack.len(),
                text::plural(&rack.len(), "tile", "tiles"),
                game_config.rack_size()
            )?;
        }
        // every arm asked every way: all, capped (the head of all), and raw
        // (all's moves), all the same on every arm
        let mut first_all = None;
        for &(arm, vocab, tables) in &every_arm {
            let board_snapshot = movegen::BoardSnapshot::new(board_tiles, game_config, vocab, klv);
            let digest = |g: &movegen::KurniaMoveGenerator,
                          head: usize,
                          line: &mut String|
             -> error::Returns<_> {
                use std::hash::{Hash, Hasher};
                let mut ordered = fash::MyHasher::default();
                let mut head_ordered = fash::MyHasher::default();
                let mut unordered = 0u64;
                for (i, p) in g.plays.iter().enumerate() {
                    line.clear();
                    write!(line, "{}", p.play.fmt(&board_snapshot)?).unwrap();
                    let mut one = fash::MyHasher::default();
                    line.hash(&mut one);
                    unordered = unordered.wrapping_add(one.finish());
                    (p.equity.raw(), &line).hash(&mut ordered);
                    if i < head {
                        (p.equity.raw(), &line).hash(&mut head_ordered);
                    }
                }
                Ok((
                    g.plays.len(),
                    ordered.finish(),
                    unordered,
                    head_ordered.finish(),
                ))
            };
            let mut generate = |g: &mut movegen::KurniaMoveGenerator, max_gen: usize| {
                let params = movegen::GenMovesParams {
                    board_snapshot: &board_snapshot,
                    rack: &rack,
                    max_gen,
                    num_exchanges_by_this_player: case.num_exchanges_by_this_player,
                    pass_policy: case.pass_policy.clone(),
                    dynamic_leaves: None,
                };
                if tables {
                    g.gen_moves_unfiltered(&params)?;
                } else {
                    g.gen_moves_unfiltered_lean(&params)?;
                }
                digest(g, case.max_gen, &mut line)
            };
            let all = every_way
                .then(|| generate(&mut move_generator, usize::MAX))
                .transpose()?;
            let capped = generate(&mut move_generator, case.max_gen)?;
            differs.clear();
            if let Some(all) = &all {
                if tables {
                    move_generator.gen_moves_raw_all_unsorted(
                        &board_snapshot,
                        &rack,
                        case.num_exchanges_by_this_player,
                        case.pass_policy.clone(),
                    )?;
                } else {
                    move_generator.gen_moves_raw_all_unsorted_lean(
                        &board_snapshot,
                        &rack,
                        case.num_exchanges_by_this_player,
                        case.pass_policy.clone(),
                    )?;
                }
                let raw = digest(&move_generator, 0, &mut line)?;
                if (capped.0, capped.1) != (case.max_gen.min(all.0), all.3) {
                    differs.push("capped is not the head of all");
                }
                if (raw.0, raw.2) != (all.0, all.2) {
                    differs.push("raw is not all");
                }
            }
            let all = all.unwrap_or(capped);
            match &first_all {
                None => first_all = Some(all),
                Some(first) => {
                    if *first != all {
                        differs.push("all is not the first arm's");
                    }
                }
            }
            for what in &differs {
                writeln!(stdout_or_stderr(), "Case {case_idx}, {arm}: {what}")?;
            }
            if !differs.is_empty() {
                disagreements += 1;
            }
        }
        writeln!(
            output,
            "=== Case {case_idx}: rack={} fen={} ===",
            case.rack, case.fen
        )
        .unwrap();
        output.push_str(&lean);
    }

    writeln!(
        stdout_or_stderr(),
        "Total: {total_moves} {}",
        text::plural(&total_moves, "move", "moves")
    )?;

    if disagreements != 0 {
        return_error!(format!(
            "the arms disagree on {disagreements} {}",
            text::plural(&disagreements, "case", "cases")
        ));
    }

    if let Some(baseline) = &baseline {
        if output == *baseline {
            writeln!(stdout_or_stderr(), "PASS: output matches baseline")?;
        } else {
            for (mine, theirs) in output.lines().zip(baseline.lines()).take(LEXICON_LINES) {
                if mine != theirs {
                    writeln!(
                        stdout_or_stderr(),
                        "lexicon differs from the one the baseline was written with"
                    )?;
                    writeln!(stdout_or_stderr(), "  baseline: {theirs}")?;
                    writeln!(stdout_or_stderr(), "  this run: {mine}")?;
                }
            }
            return_error!("output differs from baseline".into());
        }
    } else {
        write_out(&files.baseline, output.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[inline]
    fn the_command_line_is_sound() {
        <super::Cli as clap::CommandFactory>::command().debug_assert();
    }
}
