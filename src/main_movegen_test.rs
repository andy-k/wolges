// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{alphabet, display, error, fash, game_config, klv, kwg, movegen, return_error};

mod game_args;
mod movegen_replay;
mod run_line;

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

// when using "-" as output filename, print things to stderr.
#[inline]
fn boxed_stdout_or_stderr() -> Box<dyn std::io::Write> {
    if USED_STDOUT.load(std::sync::atomic::Ordering::Relaxed) {
        Box::new(std::io::stderr()) as Box<dyn std::io::Write>
    } else {
        Box::new(std::io::stdout())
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
fn lexicon_line(what: &str, bytes: &[u8]) -> String {
    use std::hash::Hasher;
    let mut hasher = fash::MyHasher::default();
    hasher.write(bytes);
    format!(
        "=== lexicon: {what} {} bytes, hash {:016x} ===",
        bytes.len(),
        hasher.finish()
    )
}

#[inline(always)]
fn parse_rack(alphabet: &alphabet::Alphabet, rack_str: &str) -> error::Returns<Vec<u8>> {
    let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let sb = rack_str.as_bytes();
    let mut rack = Vec::new();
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
    Ok(rack)
}

#[derive(clap::Args)]
struct Files {
    #[arg(help = "the word graph")]
    kwg: String,
    #[arg(help = "the leaves")]
    klv: String,
    #[arg(help = "the baseline")]
    baseline: String,
    #[arg(
        long = "repeats",
        value_name = "N",
        default_value_t = 1,
        help = "how many timed repeats each arm makes alone, after its warming one"
    )]
    passes: usize,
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
    Replay(movegen_replay::ReplayArgs),
    Capture(movegen_replay::CaptureArgs),
    Throughput(movegen_replay::ThroughputArgs),
}

#[derive(clap::Parser)]
#[command(
    about = "generate moves for fixed positions and check them against a baseline",
    arg_required_else_help = true
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[command(flatten)]
    digest: run_line::DigestArgs,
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
    cli.digest.apply();
    let (check_mode, files) = match &cli.task {
        Task::Check(files) => (true, files),
        Task::Write(files) => (false, files),
        Task::Replay(args) => return Ok(movegen_replay::replay(&cli.game, cli.kbwg, args)?),
        Task::Capture(args) => return Ok(movegen_replay::capture(&cli.game, cli.kbwg, args)?),
        Task::Throughput(args) => {
            return Ok(movegen_replay::throughput(&cli.game, cli.kbwg, args)?);
        }
    };
    let kwg_bytes = run_line::read_input(&files.kwg)?;
    let klv_bytes = run_line::read_input(&files.klv)?;
    let klv = klv::kbwg_from_bytes_alloc(klv_bytes.clone())?;
    let game_config = cli.game.make_game_config()?;
    game_config.check_klv(&klv)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.clone(), cli.kbwg)?);
    writeln!(
        boxed_stdout_or_stderr(),
        "{}",
        run_line::run_line(&std::env::args_os().collect::<Vec<_>>())
    )?;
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
            files.kwg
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
    writeln!(output, "{}", lexicon_line("kwg", kwg_bytes)).unwrap();
    writeln!(output, "{}", lexicon_line("klv", klv_bytes)).unwrap();
    let mut total_elapsed = std::time::Duration::ZERO;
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
    for (case_idx, case) in TEST_CASES.iter().enumerate() {
        let board_tiles = fen_parser.parse(case.fen)?;
        let rack = parse_rack(alphabet, case.rack)?;

        let mut lean = String::new();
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

            let t0 = std::time::Instant::now();
            if table.is_some() {
                move_generator.gen_moves_unfiltered(&params)?;
            } else {
                move_generator.gen_moves_unfiltered_lean(&params)?;
            }
            let elapsed = t0.elapsed();
            total_elapsed += elapsed;

            let mut list = String::new();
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
                boxed_stdout_or_stderr(),
                "Case {case_idx}{arm}: {} moves, {elapsed:?}",
                move_generator.plays.len()
            )?;
            total_moves += move_generator.plays.len();
            if table.is_none() {
                lean = list;
            } else if list != lean {
                writeln!(
                    boxed_stdout_or_stderr(),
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
                boxed_stdout_or_stderr(),
                "Case {case_idx}: not asked every way: under jumbled rules every arrangement of {} tiles, past a rack's {}, is a play",
                rack.len(),
                game_config.rack_size()
            )?;
        }
        // every arm asked every way: all, capped (the head of all), and raw
        // (all's moves), all the same on every arm
        let mut first_all = None;
        for &(arm, vocab, tables) in &every_arm {
            let board_snapshot = movegen::BoardSnapshot::new(board_tiles, game_config, vocab, klv);
            let digest = |g: &movegen::KurniaMoveGenerator, head: usize| -> error::Returns<_> {
                use std::hash::{Hash, Hasher};
                let mut ordered = fash::MyHasher::default();
                let mut head_ordered = fash::MyHasher::default();
                let mut unordered = 0u64;
                let mut line = String::new();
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
            let generate = |g: &mut movegen::KurniaMoveGenerator, max_gen: usize| {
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
                digest(g, case.max_gen)
            };
            let all = every_way
                .then(|| generate(&mut move_generator, usize::MAX))
                .transpose()?;
            let capped = generate(&mut move_generator, case.max_gen)?;
            let mut differs = Vec::new();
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
                let raw = digest(&move_generator, 0)?;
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
                writeln!(boxed_stdout_or_stderr(), "Case {case_idx}, {arm}: {what}")?;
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
        boxed_stdout_or_stderr(),
        "Total: {total_moves} moves, {total_elapsed:?}"
    )?;

    // each arm timed alone, the production table arm (detected) among them:
    // its own generator, warmed by an untimed pass over every case, then a
    // timed pass; the tables were built above, outside every timer
    let mut cases = Vec::with_capacity(TEST_CASES.len());
    for case in TEST_CASES.iter() {
        let board_tiles = fen_parser.parse(case.fen)?.to_vec();
        cases.push((case, board_tiles, parse_rack(alphabet, case.rack)?));
    }
    for &(arm, vocab, tables) in &every_arm {
        let mut generator = movegen::KurniaMoveGenerator::new(game_config);
        let mut timed = std::time::Duration::ZERO;
        for pass in 0..=files.passes {
            let warm = pass == 0;
            for (case, board_tiles, rack) in &cases {
                let board_snapshot =
                    movegen::BoardSnapshot::new(board_tiles, game_config, vocab, klv);
                let params = movegen::GenMovesParams {
                    board_snapshot: &board_snapshot,
                    rack,
                    max_gen: case.max_gen,
                    num_exchanges_by_this_player: case.num_exchanges_by_this_player,
                    pass_policy: case.pass_policy.clone(),
                    dynamic_leaves: None,
                };
                let t0 = std::time::Instant::now();
                if tables {
                    generator.gen_moves_unfiltered(&params)?;
                } else {
                    generator.gen_moves_unfiltered_lean(&params)?;
                }
                if !warm {
                    timed += t0.elapsed();
                }
            }
        }
        writeln!(
            boxed_stdout_or_stderr(),
            "Timed alone, {arm}: {timed:?} over {} repeats",
            files.passes
        )?;
    }

    if disagreements != 0 {
        return_error!(format!("the arms disagree on {disagreements} cases"));
    }

    if let Some(baseline) = &baseline {
        if output == *baseline {
            writeln!(boxed_stdout_or_stderr(), "PASS: output matches baseline")?;
        } else {
            for (mine, theirs) in output.lines().zip(baseline.lines()).take(LEXICON_LINES) {
                if mine != theirs {
                    writeln!(
                        boxed_stdout_or_stderr(),
                        "lexicon differs from the one the baseline was written with"
                    )?;
                    writeln!(boxed_stdout_or_stderr(), "  baseline: {theirs}")?;
                    writeln!(boxed_stdout_or_stderr(), "  this run: {mine}")?;
                }
            }
            return_error!("output differs from baseline".into());
        }
    } else {
        write_out(&files.baseline, output.as_bytes())?;
    }
    Ok(())
}
