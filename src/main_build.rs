// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::kwg::Node;
use wolges::{alphabet, bites, build, equity, error, fash, klv, kwg, lexport, prob, text};

// the words of a word list, a line each: a line ends at "\n", "\r\n", or a
// lone "\r", and a word at its first blank; an empty line is no word
#[inline]
fn parse_machine_words(
    alphabet_reader: &alphabet::AlphabetReader,
    giant_string: &str,
) -> error::Returns<Vec<bites::Bites>> {
    let mut machine_words = Vec::<bites::Bites>::new();
    let mut v = Vec::new();
    for s in text::lines(giant_string) {
        if s.is_empty() {
            continue;
        }
        let sb = s.as_bytes();
        v.clear();
        let mut ix = 0;
        while ix < sb.len() {
            if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                v.push(tile);
                ix = end_ix;
            } else if ix > 0 && sb[ix] <= b' ' {
                break;
            } else {
                wolges::return_error!(format!(
                    "invalid tile after {} in {s}",
                    error::Quoted(&s[..ix]),
                    s = error::Quoted(&s)
                ));
            }
        }
        machine_words.push(v[..].into());
    }
    Ok(machine_words)
}

// the lines, as they came, whose word holds from min_len to max_len tiles: a
// word ends at its first blank, as in a word list; an empty line is no word. A
// line ends at "\n", "\r\n", or a lone "\r", and each kept one at "\n"
#[inline(always)]
fn trim_words(
    alphabet_reader: &alphabet::AlphabetReader,
    giant_string: &str,
    min_len: usize,
    max_len: usize,
) -> error::Returns<String> {
    let mut kept = String::new();
    let mut v = Vec::new();
    for s in text::lines(giant_string) {
        if s.is_empty() {
            continue;
        }
        let sb = s.as_bytes();
        v.clear();
        let mut ix = 0;
        while ix < sb.len() {
            if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                v.push(tile);
                ix = end_ix;
            } else if ix > 0 && sb[ix] <= b' ' {
                break;
            } else {
                wolges::return_error!(format!(
                    "invalid tile after {} in {s}",
                    error::Quoted(&s[..ix]),
                    s = error::Quoted(&s)
                ));
            }
        }
        if (min_len..=max_len).contains(&v.len()) {
            kept.push_str(s);
            kept.push('\n');
        }
    }
    Ok(kept)
}

// the first header records of a csv as they are, then those whose field at
// column (0 the first) holds from min_len to max_len tiles, read and written
// by the csv crate, so a quoted field counts unquoted
#[inline(always)]
fn trim_csv<R: std::io::Read, W: std::io::Write>(
    alphabet_reader: &alphabet::AlphabetReader,
    input: R,
    output: W,
    column: usize,
    header: usize,
    min_len: usize,
    max_len: usize,
) -> error::Returns<()> {
    let mut csv_in = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(input);
    let mut csv_out = csv::WriterBuilder::new().flexible(true).from_writer(output);
    let mut v = Vec::new();
    // each line read into the one record
    let mut record = csv::StringRecord::new();
    for i in 0usize.. {
        if !csv_in.read_record(&mut record)? {
            break;
        }
        if i >= header {
            let Some(field) = record.get(column) else {
                wolges::return_error!(format!("record {} has no field {}", i + 1, column + 1));
            };
            alphabet_reader.set_word(field, &mut v)?;
            if !(min_len..=max_len).contains(&v.len()) {
                continue;
            }
        }
        csv_out.write_record(&record)?;
    }
    csv_out.flush()?;
    Ok(())
}

#[inline]
fn read_machine_words(
    alphabet_reader: &alphabet::AlphabetReader,
    giant_string: &str,
) -> error::Returns<Box<[bites::Bites]>> {
    let mut machine_words = parse_machine_words(alphabet_reader, giant_string)?;
    machine_words.sort_unstable();
    machine_words.dedup();
    Ok(machine_words.into_boxed_slice())
}

#[inline]
fn read_machine_words_sorted_by_length(
    alphabet_reader: &alphabet::AlphabetReader,
    giant_string: &str,
) -> error::Returns<Box<[bites::Bites]>> {
    let mut machine_words = parse_machine_words(alphabet_reader, giant_string)?;
    machine_words.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    machine_words.dedup();
    Ok(machine_words.into_boxed_slice())
}

use std::io::Write;
use std::str::FromStr;

// a leave table's leaves and values, its leaves' graph repacked into kbwg's
// layout first, the one layout the engine works in
#[inline]
fn read_leaves_kbwg(path: &str) -> error::Returns<Vec<(bites::Bites, f32)>> {
    let mut bytes = std::fs::read(path)?;
    klv::repack_in_place::<kwg::Node22, kwg::Node24>(&mut bytes)?;
    klv::read_leaves_alloc::<kwg::Node24>(&bytes)
}

// a load keeps round(v * SCALE) in an i32
#[inline(always)]
fn leave_value(leave: &str, value: &str) -> error::Returns<f32> {
    let v = f32::from_str(value)?;
    let milli = (f64::from(v) * f64::from(equity::SCALE)).round();
    if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&milli) {
        Ok(v)
    } else {
        Err(format!(
            "{leave} has the value {value}, which a klv cannot hold",
            leave = error::Quoted(&leave),
            value = error::Quoted(&value)
        )
        .into())
    }
}

// a leave and what its record says of it, with its first tiles as a number
// that orders as they do and where its record starts in the input
struct LeaveRecord<T> {
    key: u64, // the first 8 tiles, big-endian, 0 past the last
    leave: bites::Bites,
    position: u64,
    value: T,
}

// the first record, in the input's order, whose leave an earlier one had, of
// these records sorted by leave and then by position
#[inline]
fn first_duplicate<T>(sorted: &[LeaveRecord<T>]) -> Option<&LeaveRecord<T>> {
    sorted
        .windows(2)
        .filter(|pair| pair[0].leave == pair[1].leave)
        .map(|pair| &pair[1])
        .min_by_key(|leave_record| leave_record.position)
}

// the error a duplicate record gives, its leave in tile order
#[inline(never)]
fn duplicate_error<T>(alph: &alphabet::Alphabet, duplicate: &LeaveRecord<T>) -> error::BoxAnyError {
    error::new(format!(
        "duplicate record {}",
        alph.fmt_rack(&duplicate.leave[..])
    ))
    .into()
}

// the records sorted by leave and then by position
#[inline(always)]
fn sort_leave_records<T>(records: &mut [LeaveRecord<T>]) {
    records.sort_unstable_by(|a, b| {
        a.key
            .cmp(&b.key)
            .then_with(|| a.leave.cmp(&b.leave))
            .then_with(|| a.position.cmp(&b.position))
    });
}

// a leave table's leave,value records, each leave's tiles in ascending order,
// value giving what is kept of each record: ascending, each leave once. The
// first error in the input's order is the one given, a duplicate leave's among
// them, as if each record were checked against those before it
#[inline]
fn read_leave_records<T>(
    input: &[u8],
    alph: &alphabet::Alphabet,
    mut value: impl FnMut(&csv::StringRecord) -> error::Returns<T>,
) -> error::Returns<Vec<(bites::Bites, T)>> {
    let alphabet_reader = alphabet::AlphabetReader::new_for_racks(alph);
    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(input);
    let mut records = Vec::<LeaveRecord<T>>::new();
    let mut record = csv::StringRecord::new();
    let mut v = Vec::new();
    loop {
        let read = (|| -> error::Returns<Option<LeaveRecord<T>>> {
            if !csv_reader.read_record(&mut record)? {
                return Ok(None);
            }
            if record.len() < 2 {
                wolges::return_error!(format!(
                    "{} is not a leave and a value",
                    error::Joined(record.iter().map(error::Quoted), ",")
                ));
            }
            alphabet_reader.set_word(&record[0], &mut v)?;
            v.sort_unstable();
            let mut key = [0u8; 8];
            let num_key_tiles = v.len().min(key.len());
            key[..num_key_tiles].copy_from_slice(&v[..num_key_tiles]);
            Ok(Some(LeaveRecord {
                key: u64::from_be_bytes(key),
                leave: v[..].into(),
                position: record.position().map_or(0, |position| position.byte()),
                value: value(&record)?,
            }))
        })();
        match read {
            Ok(Some(leave_record)) => records.push(leave_record),
            Ok(None) => break,
            Err(e) => {
                // a duplicate before this record is the first error
                sort_leave_records(&mut records);
                return Err(first_duplicate(&records)
                    .map_or(e, |duplicate| duplicate_error(alph, duplicate)));
            }
        }
    }
    sort_leave_records(&mut records);
    if let Some(duplicate) = first_duplicate(&records) {
        return Err(duplicate_error(alph, duplicate));
    }
    Ok(records
        .into_iter()
        .map(|leave_record| (leave_record.leave, leave_record.value))
        .collect())
}

// a leave table's graph and its values, the values written by write_value
#[inline]
fn write_leaves<T>(
    leaves: &[(bites::Bites, T)],
    build_layout: build::BuildLayout,
    value_size: usize,
    write_value: impl Fn(&T, &mut [u8]),
) -> error::Returns<Vec<u8>> {
    let mut sorted_machine_words = Vec::with_capacity(leaves.len());
    sorted_machine_words.extend(leaves.iter().map(|(leave, _)| leave.clone()));
    let leaves_kwg = build::build(
        build::BuildContent::DawgOnly,
        build_layout,
        build::BuildOrder::Sorted,
        &sorted_machine_words,
    )?;
    drop(sorted_machine_words);
    let mut bin = vec![0; 2 * 4 + leaves_kwg.len() + leaves.len() * value_size];
    let mut w = 0;
    bin[w..w + 4].copy_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
    w += 4;
    bin[w..w + leaves_kwg.len()].copy_from_slice(&leaves_kwg);
    w += leaves_kwg.len();
    bin[w..w + 4].copy_from_slice(&u32::try_from(leaves.len())?.to_le_bytes());
    w += 4;
    for (_, v) in leaves {
        write_value(v, &mut bin[w..w + value_size]);
        w += value_size;
    }
    assert_eq!(w, bin.len());
    Ok(bin)
}

#[inline]
fn build_leaves_scaled_i16<Readable: std::io::Read>(
    mut f: Readable,
    alph: alphabet::Alphabet,
    build_layout: build::BuildLayout,
    scale: f32,
) -> error::Returns<Vec<u8>> {
    let mut input = Vec::new();
    f.read_to_end(&mut input)?;
    let leaves = read_leave_records(&input, &alph, |record| {
        let rounded_leave = (leave_value(&record[0], &record[1])? * scale).round();
        let int_leave = rounded_leave as i16;
        if (f32::from(int_leave) - rounded_leave).abs() != 0.0 {
            wolges::return_error!(format!(
                "for {}: {} (f32) {} (*{}) {} (round) {} (int) {} (float) {} (-) {} (abs) {}",
                &record[0],
                &record[1],
                f32::from_str(&record[1])?,
                scale,
                f32::from_str(&record[1])? * scale,
                rounded_leave,
                int_leave,
                f32::from(int_leave),
                f32::from(int_leave) - rounded_leave,
                (f32::from(int_leave) - rounded_leave).abs(),
            ));
        }
        Ok(int_leave)
    })?;
    write_leaves(&leaves, build_layout, 2, |v, out| {
        out.copy_from_slice(&v.to_le_bytes())
    })
}

// leaves, ascending, each once
#[inline]
fn write_leaves_f32(
    leaves: &[(bites::Bites, f32)],
    build_layout: build::BuildLayout,
) -> error::Returns<Vec<u8>> {
    write_leaves(leaves, build_layout, 4, |v, out| {
        out.copy_from_slice(&v.to_le_bytes())
    })
}

// a leave table's leaves, ascending, each once, with their values
#[inline]
fn read_leaves_f32<Readable: std::io::Read>(
    mut f: Readable,
    alph: &alphabet::Alphabet,
) -> error::Returns<Vec<(bites::Bites, f32)>> {
    let mut input = Vec::new();
    f.read_to_end(&mut input)?;
    read_leave_records(&input, alph, |record| leave_value(&record[0], &record[1]))
}

#[inline]
fn refuse_a_wider_graph<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    alphabet: &alphabet::Alphabet,
    kwg_path: &str,
) -> error::Returns<()> {
    let alphabet_len = alphabet.len();
    if kwg.fits_alphabet(alphabet_len) {
        return Ok(());
    }
    wolges::return_error!(format!(
        "{} has tiles past these {alphabet_len} {}",
        error::ShellWord(kwg_path),
        text::plural(&alphabet_len, "tile", "tiles"),
    ));
}

static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// support "-" to mean stdout.
#[inline]
fn make_writer(filename: &str) -> std::io::Result<wolges::whole_file::Output> {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    wolges::whole_file::Output::create(filename)
}

// bytes written whole to filename, as make_writer writes
#[inline]
fn write_out(filename: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut out = make_writer(filename)?;
    out.write_all(bytes)?;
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

// support "-" to mean stdin.
#[inline]
fn make_reader(filename: &str) -> Result<Box<dyn std::io::Read>, std::io::Error> {
    Ok(if filename == "-" {
        Box::new(std::io::stdin())
    } else {
        Box::new(std::fs::File::open(filename)?)
    })
}

// slower than std::fs::read_to_string because it cannot preallocate the correct size.
fn read_to_string(reader: &mut Box<dyn std::io::Read>) -> Result<String, std::io::Error> {
    let mut s = String::new();
    reader.read_to_string(&mut s)?;
    Ok(s)
}

#[derive(Clone, clap::ValueEnum)]
enum Graph {
    Gaddawg,
    Dawg,
}

#[derive(Clone, clap::ValueEnum)]
enum Words {
    Plain,
    Alphagrams,
    Reversed,
    #[value(name = "plain+reversed")]
    PlainReversed,
}

#[derive(Clone, clap::ValueEnum)]
enum Layout {
    Wolges,
    Magpie,
    Magpiemerged,
    Legacy,
    Experimental,
}

impl Layout {
    #[inline(always)]
    fn build_layout(&self) -> build::BuildLayout {
        match self {
            Layout::Wolges => build::BuildLayout::Wolges,
            Layout::Magpie => build::BuildLayout::Magpie,
            Layout::Magpiemerged => build::BuildLayout::MagpieMerged,
            Layout::Legacy => build::BuildLayout::Legacy,
            Layout::Experimental => build::BuildLayout::Experimental,
        }
    }
}

#[derive(Clone, clap::ValueEnum)]
enum KlvFormat {
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    #[value(name = "16")]
    Sixteen,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(reordered, "no-reordered")))]
#[command(arg(wolges::twin!(score, "no-score")))]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(blanks, "no-blanks")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Kwg {
    #[arg(help = "the words, one a line")]
    word_list: String,
    #[arg(help = "the word graph to write")]
    out: String,
    #[arg(
        long,
        value_enum,
        help = "gaddawg (dawg and gaddag) or dawg alone [default: gaddawg; dawg for --words alphagrams or --blanks]"
    )]
    graph: Option<Graph>,
    #[arg(
        long,
        value_enum,
        default_value = "plain",
        help = "the words as listed, their alphagrams, the words written backward, or the words both ways"
    )]
    words: Words,
    #[arg(
        long,
        value_enum,
        default_value = "wolges",
        help = "where the nodes go: magpie is bigger and magpie-style, magpiemerged is magpie ordering with wolges merging, legacy is the former default"
    )]
    layout: Layout,
    #[arg(
        long,
        help = "a smaller graph: each node's children in whatever order shares the most nodes, instead of in tile order (not for alphagrams)"
    )]
    #[arg(overrides_with = "reordered_twin")]
    reordered: bool,
    #[arg(long, help = "one representative tile for each score")]
    #[arg(overrides_with = "score_twin")]
    score: bool,
    #[arg(
        long,
        help = "the wider format, kbwg (16M nodes instead of 4M; not widely read)"
    )]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "a word may hold ? (tile 0); the graph is then a dawg")]
    #[arg(overrides_with = "blanks_twin")]
    blanks: bool,
}

#[derive(clap::Args)]
struct Klv {
    #[arg(help = "the leaves and their values, leave,value a line")]
    leaves: String,
    #[arg(help = "the klv to write")]
    out: String,
    #[arg(
        long = "klv-format",
        value_name = "N",
        value_enum,
        default_value = "2",
        help = "2 (klv2, preferred), 1 (klv, deprecated?) or 16 (klv16, magpie-retro)"
    )]
    klv: KlvFormat,
    #[arg(long, value_enum, default_value = "wolges", help = "as for kwg")]
    layout: Layout,
}

#[derive(clap::Args)]
struct Blend {
    #[arg(help = "the first klv")]
    a: String,
    #[arg(help = "the second klv")]
    b: String,
    #[arg(
        allow_negative_numbers = true,
        help = "how much of the second table to take: 0 is the first table alone, 1 the second"
    )]
    weight: f64,
    #[arg(help = "the klv2 to write")]
    out: String,
    #[arg(long, value_enum, default_value = "wolges", help = "as for kwg")]
    layout: Layout,
}

#[derive(clap::Args)]
struct Macondo {
    #[arg(help = "the word graph")]
    kwg: String,
    #[arg(help = "the lexicon name to save")]
    name: String,
    #[arg(help = "the dawg to write")]
    dawg: String,
    #[arg(help = "the gaddag to write")]
    gaddag: String,
}

#[derive(clap::Args)]
struct Lxd {
    #[arg(help = "the word graph")]
    kwg: String,
    #[arg(help = "the title, for example \"CSW24 something\"")]
    title: String,
    #[arg(help = "the date, for example \"17 June 2021\"")]
    date: String,
    #[arg(help = "the lxd to write")]
    out: String,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(len, "no-len")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct SortWords {
    #[arg(help = "the words, one a line")]
    word_list: String,
    #[arg(help = "the sorted words to write")]
    out: String,
    #[arg(long, help = "by length first")]
    #[arg(overrides_with = "len_twin")]
    len: bool,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(len, "no-len")))]
#[command(arg(wolges::twin!(val, "no-val")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct SortLeaves {
    #[arg(help = "the leaves and their values, leave,value a line")]
    leaves: String,
    #[arg(help = "the sorted leaves to write")]
    out: String,
    #[arg(long, help = "by length first")]
    #[arg(overrides_with = "len_twin")]
    len: bool,
    #[arg(long, help = "by value, highest first (after length, with --len)")]
    #[arg(overrides_with = "val_twin")]
    val: bool,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(csv, "no-csv")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Trim {
    #[arg(help = "the words, one a line; with --csv, a csv whose --column holds the tiles")]
    input: String,
    #[arg(help = "the words or records kept, in their order")]
    out: String,
    #[arg(long, help = "keep at least this many tiles (absent, no least)")]
    min_length: Option<usize>,
    #[arg(long, help = "keep at most this many tiles (absent, no most)")]
    max_length: Option<usize>,
    #[arg(
        long,
        help = "the input is a csv, read and written by the csv crate: leaves, summaries, playability or probability"
    )]
    #[arg(overrides_with = "csv_twin")]
    csv: bool,
    #[arg(
        long,
        requires = "csv",
        required_if_eq("csv", "true"),
        help = "with --csv, the field that holds the tiles, 1 the first"
    )]
    column: Option<std::num::NonZeroUsize>,
    #[arg(
        long,
        requires = "csv",
        default_value_t = 0,
        help = "with --csv, the first records kept as they are, for example a header"
    )]
    header: usize,
}

#[derive(clap::Subcommand)]
enum Task {
    #[command(about = "just to test")]
    Auto,
    #[command(about = "generate a word graph from a word list")]
    Kwg(Kwg),
    #[command(about = "generate a klv from leave,value lines")]
    Klv(Klv),
    #[command(
        about = "blend two klvs into one klv2; a leave only one klv lists keeps that klv's value"
    )]
    Blend(Blend),
    #[command(about = "read a word graph, save macondo dawg and gaddag with the lexicon name")]
    Macondo(Macondo),
    #[command(about = "read a word graph, save lxd with the title and date")]
    Lxd(Lxd),
    #[command(about = "rewrite words, unique and sorted")]
    SortWords(SortWords),
    #[command(about = "rewrite leave,value lines, sorted")]
    SortLeaves(SortLeaves),
    #[command(
        about = "keep the words, or the csv records, whose tiles number from --min-length to --max-length"
    )]
    Trim(Trim),
}

#[derive(clap::Parser)]
#[command(
    about = "build word graphs and klvs",
    version = wolges::VERSION,
    arg_required_else_help = true,
    after_help = concat!(
        "a task that reads tiles takes them by --tiles, bundled tiles such as
english, french, super-english, or hex, as in --tiles english kwg words.txt
words.kwg, or by --tiles-file, a file in the form of src/alphabets/*.txt.
input/output files can be \"-\" (not advisable for binary files)",
        "\n\n",
        wolges::twins_help!()
    )
)]
struct Cli {
    #[arg(long, value_name = "NAME", help = "bundled tiles, by their name")]
    tiles: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "tiles",
        help = "a tiles file, as src/alphabets/*.txt, instead of bundled tiles"
    )]
    tiles_file: Option<String>,
    #[command(subcommand)]
    task: Task,
}

#[inline]
fn make_kwg(args: &Kwg, alph: &alphabet::Alphabet) -> error::Returns<bites::Bites> {
    let dawg = match args.graph {
        Some(Graph::Dawg) => true,
        Some(Graph::Gaddawg) => {
            if args.blanks {
                return Err("--blanks makes a dawg: tile 0 is the gaddag's separator".into());
            }
            false
        }
        None => args.blanks || matches!(args.words, Words::Alphagrams),
    };
    if args.reordered && matches!(args.words, Words::Alphagrams) {
        return Err("alphagrams cannot be reordered: an alpha dawg is walked in tile order".into());
    }
    let alphabet_reader = if args.blanks {
        alphabet::AlphabetReader::new_for_racks(alph)
    } else if args.score {
        alphabet::AlphabetReader::new_for_word_scores(alph)
    } else {
        alphabet::AlphabetReader::new_for_words(alph)
    };
    let mut words = read_machine_words(
        &alphabet_reader,
        &read_to_string(&mut make_reader(&args.word_list)?)?,
    )?;
    if args.blanks && args.score {
        let mut scored = words
            .iter()
            .map(|word| {
                word.iter()
                    .map(|&tile| alph.representative_same_score_tile(tile))
                    .collect::<Vec<_>>()[..]
                    .into()
            })
            .collect::<Vec<bites::Bites>>();
        scored.sort_unstable();
        scored.dedup();
        words = scored.into_boxed_slice();
    }
    let words = match args.words {
        Words::Plain => words,
        Words::Alphagrams => build::make_alphagrams(&words)?,
        Words::Reversed | Words::PlainReversed => {
            let mut all = Vec::with_capacity(words.len() * 2);
            if matches!(args.words, Words::PlainReversed) {
                all.extend_from_slice(&words);
            }
            let mut v = Vec::new();
            for word in &words[..] {
                v.clear();
                v.extend_from_slice(word);
                v.reverse();
                all.push(v[..].into());
            }
            all.sort_unstable();
            all.dedup();
            all.into_boxed_slice()
        }
    };
    let build_content = if dawg {
        build::BuildContent::DawgOnly
    } else {
        build::BuildContent::Gaddawg
    };
    let build_order = if args.reordered {
        build::BuildOrder::Reordered
    } else {
        build::BuildOrder::Sorted
    };
    if args.kbwg {
        build::build_big(
            build_content,
            args.layout.build_layout(),
            build_order,
            &words,
        )
    } else {
        build::build(
            build_content,
            args.layout.build_layout(),
            build_order,
            &words,
        )
    }
}

#[inline]
fn do_task<AlphabetMaker: FnOnce() -> error::Returns<alphabet::Alphabet>>(
    task: &Task,
    make_alphabet: AlphabetMaker,
) -> error::Returns<()> {
    match task {
        Task::Auto => old_main(),
        Task::Kwg(args) => {
            let built = make_kwg(args, &make_alphabet()?)?;
            write_out(&args.out, &built)?;
            Ok(())
        }
        Task::Klv(args) => {
            let alphabet = make_alphabet()?;
            let built = match args.klv {
                KlvFormat::Two => write_leaves_f32(
                    &read_leaves_f32(&mut make_reader(&args.leaves)?, &alphabet)?,
                    args.layout.build_layout(),
                )?,
                KlvFormat::One | KlvFormat::Sixteen => build_leaves_scaled_i16(
                    &mut make_reader(&args.leaves)?,
                    alphabet,
                    args.layout.build_layout(),
                    if matches!(args.klv, KlvFormat::One) {
                        256.0
                    } else {
                        8.0
                    },
                )?,
            };
            write_out(&args.out, &built)?;
            Ok(())
        }
        Task::Blend(args) => {
            let weight = args.weight;
            if !weight.is_finite() {
                return Err("blend needs a finite weight".into());
            }
            let leaves_a = read_leaves_kbwg(&args.a)?;
            let leaves_b = read_leaves_kbwg(&args.b)?;
            let num_a = leaves_a.len();
            let num_b = leaves_b.len();
            let mut mixed = fash::MyHashMap::<bites::Bites, f64>::default();
            for (leave, value) in leaves_b {
                mixed.insert(leave, f64::from(value));
            }
            let mut in_both = 0usize;
            for (leave, value) in leaves_a {
                let value_a = f64::from(value);
                mixed
                    .entry(leave)
                    .and_modify(|value_b| {
                        in_both += 1;
                        *value_b = (1.0 - weight) * value_a + weight * *value_b;
                    })
                    .or_insert(value_a);
            }
            let mut leaves = mixed
                .drain()
                .map(|(leave, value)| {
                    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
                        return Err("a blended leave does not fit in f32".into());
                    }
                    Ok((leave, value as f32))
                })
                .collect::<error::Returns<Vec<_>>>()?;
            leaves.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            drop(mixed);
            let mut out = make_writer(&args.out)?;
            writeln!(
                boxed_stdout_or_stderr(),
                "blended {in_both} {} at weight {weight}, kept {} found only in {} and {} found only in {}",
                text::plural(&in_both, "leave", "leaves"),
                num_a - in_both,
                args.a,
                num_b - in_both,
                args.b,
            )?;
            out.write_all(&write_leaves_f32(&leaves, args.layout.build_layout())?)?;
            out.done()?;
            Ok(())
        }
        Task::Macondo(args) => {
            let alphabet = make_alphabet()?;
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read(&args.kwg)?, false)?;
            refuse_a_wider_graph(&kwg, &alphabet, &args.kwg)?;
            write_out(
                &args.dawg,
                &lexport::to_macondo(&kwg, &alphabet, &args.name, lexport::MacondoFormat::Dawg)?,
            )?;
            write_out(
                &args.gaddag,
                &lexport::to_macondo(&kwg, &alphabet, &args.name, lexport::MacondoFormat::Gaddag)?,
            )?;
            Ok(())
        }
        Task::Lxd(args) => {
            let alphabet = make_alphabet()?;
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read(&args.kwg)?, false)?;
            refuse_a_wider_graph(&kwg, &alphabet, &args.kwg)?;
            write_out(
                &args.out,
                &lexport::to_lxd(&kwg, &alphabet, &args.title, &args.date)?,
            )?;
            Ok(())
        }
        Task::SortWords(args) => {
            let alphabet = make_alphabet()?;
            // allow "?" for more flexibility.
            let alphabet_reader = alphabet::AlphabetReader::new_for_racks(&alphabet);
            let giant_string = read_to_string(&mut make_reader(&args.word_list)?)?;
            let words = &if args.len {
                read_machine_words_sorted_by_length(&alphabet_reader, &giant_string)?
            } else {
                read_machine_words(&alphabet_reader, &giant_string)?
            };
            let mut ret = String::new();
            for word in words {
                for &tile in &word[..] {
                    ret.push_str(alphabet.of_rack(tile).unwrap());
                }
                ret.push('\n');
            }
            write_out(&args.out, ret.as_bytes())?;
            Ok(())
        }
        Task::SortLeaves(args) => {
            let alphabet = make_alphabet()?;
            let mut leaves = read_leaves_f32(&mut make_reader(&args.leaves)?, &alphabet)?;
            match (args.len, args.val) {
                (false, false) => {
                    leaves.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                }
                (true, false) => {
                    leaves.sort_unstable_by(|a, b| {
                        a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0))
                    });
                }
                (false, true) => {
                    leaves.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
                (true, true) => {
                    leaves.sort_unstable_by(|a, b| {
                        a.0.len()
                            .cmp(&b.0.len())
                            .then_with(|| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)))
                    });
                }
            }
            let mut csv_out = csv::Writer::from_writer(make_writer(&args.out)?);
            let mut s = String::new();
            let mut value_text = String::new();
            for (k, v) in leaves {
                s.clear();
                for &tile in &k[..] {
                    s.push_str(alphabet.of_rack(tile).unwrap());
                }
                klv::value_text_into(v, &mut value_text);
                csv_out.serialize((&s, &value_text))?;
            }
            csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::Trim(args) => {
            let min_len = args.min_length.unwrap_or(0);
            let max_len = args.max_length.unwrap_or(usize::MAX);
            let alphabet = make_alphabet()?;
            // a leave may hold ? (tile 0), as sort-words and sort-leaves allow
            let alphabet_reader = alphabet::AlphabetReader::new_for_racks(&alphabet);
            // a column is given exactly when the input is a csv
            if let Some(column) = args.column {
                let mut out = make_writer(&args.out)?;
                trim_csv(
                    &alphabet_reader,
                    make_reader(&args.input)?,
                    &mut out,
                    column.get() - 1,
                    args.header,
                    min_len,
                    max_len,
                )?;
                Ok(out.done()?)
            } else {
                let kept = trim_words(
                    &alphabet_reader,
                    &read_to_string(&mut make_reader(&args.input)?)?,
                    min_len,
                    max_len,
                )?;
                write_out(&args.out, kept.as_bytes())?;
                Ok(())
            }
        }
    }
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    if let Task::Auto = cli.task {
        return Ok(old_main()?);
    }
    let t0 = std::time::Instant::now();
    do_task(&cli.task, || {
        alphabet::make_alphabet_named_or_from_file(
            cli.tiles.as_deref(),
            cli.tiles_file.as_deref().map(std::path::Path::new),
            &|path| Ok(std::fs::read_to_string(path)?),
        )
    })?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

#[inline]
fn old_main() -> error::Returns<()> {
    std::fs::write(
        "lexbin/CSW24.klv2",
        write_leaves_f32(
            &read_leaves_f32(
                Box::new(std::fs::File::open("lexsrc/CSW24.csv")?),
                &alphabet::make_english_alphabet(),
            )?,
            build::BuildLayout::Wolges,
        )?,
    )?;
    {
        let t0 = std::time::Instant::now();
        std::fs::write(
            "lexbin/CSW24.kwg",
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &read_machine_words(
                    &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                    &std::fs::read_to_string("lexsrc/CSW24.txt")?,
                )?,
            )?,
        )?;
        writeln!(
            std::io::stdout(),
            "{:?} for reading+building+writing CSW24 kwg",
            t0.elapsed()
        )?;
    }
    {
        let t0 = std::time::Instant::now();
        std::fs::write(
            "lexbin/CSW24.kad",
            build::build(
                build::BuildContent::DawgOnly,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &build::make_alphagrams(&read_machine_words(
                    &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                    &std::fs::read_to_string("lexsrc/CSW24.txt")?,
                )?)?,
            )?,
        )?;
        writeln!(
            std::io::stdout(),
            "{:?} for reading+building+writing CSW24 alpha dawg",
            t0.elapsed()
        )?;
    }
    std::fs::write(
        "lexbin/NWL23.kwg",
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &read_machine_words(
                &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                &std::fs::read_to_string("lexsrc/NWL23.txt")?,
            )?,
        )?,
    )?;
    std::fs::write(
        "lexbin/ECWL.kwg",
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &read_machine_words(
                &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                &std::fs::read_to_string("lexsrc/ECWL.txt")?,
            )?,
        )?,
    )?;
    if true {
        let t0 = std::time::Instant::now();
        std::fs::write(
            "lexbin/OSPS49.kwg",
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &read_machine_words(
                    &alphabet::AlphabetReader::new_for_words(&alphabet::make_polish_alphabet()),
                    &std::fs::read_to_string("lexsrc/OSPS49.txt")?,
                )?,
            )?,
        )?;
        writeln!(
            std::io::stdout(),
            "{:?} for reading+building+writing polish gaddawg",
            t0.elapsed()
        )?;
    }

    if true {
        let english_alphabet = alphabet::make_english_alphabet();
        let polish_alphabet = alphabet::make_polish_alphabet();
        let t0 = std::time::Instant::now();
        {
            let t0 = std::time::Instant::now();
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read("lexbin/CSW24.kwg")?, false)?;
            writeln!(
                std::io::stdout(),
                "{:?} for rereading CSW24.kwg",
                t0.elapsed()
            )?;
            let t0 = std::time::Instant::now();
            std::fs::write(
                "lexbin/CSW24.dawg",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "CSW24",
                    lexport::MacondoFormat::Dawg,
                )?,
            )?;
            writeln!(
                std::io::stdout(),
                "{:?} for exporting CSW24 dawg",
                t0.elapsed()
            )?;
            let t0 = std::time::Instant::now();
            std::fs::write(
                "lexbin/CSW24.gaddag",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "CSW24",
                    lexport::MacondoFormat::Gaddag,
                )?,
            )?;
            writeln!(
                std::io::stdout(),
                "{:?} for exporting CSW24 gaddag",
                t0.elapsed()
            )?;
        }
        {
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read("lexbin/NWL23.kwg")?, false)?;
            std::fs::write(
                "lexbin/NWL23.dawg",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "NWL23",
                    lexport::MacondoFormat::Dawg,
                )?,
            )?;
            std::fs::write(
                "lexbin/NWL23.gaddag",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "NWL23",
                    lexport::MacondoFormat::Gaddag,
                )?,
            )?;
        }
        {
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read("lexbin/ECWL.kwg")?, false)?;
            std::fs::write(
                "lexbin/ECWL.dawg",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "ECWL",
                    lexport::MacondoFormat::Dawg,
                )?,
            )?;
            std::fs::write(
                "lexbin/ECWL.gaddag",
                lexport::to_macondo(
                    &kwg,
                    &english_alphabet,
                    "ECWL",
                    lexport::MacondoFormat::Gaddag,
                )?,
            )?;
        }
        writeln!(
            std::io::stdout(),
            "{:?} for exporting many files",
            t0.elapsed()
        )?;
        if true {
            let t0 = std::time::Instant::now();
            let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read("lexbin/OSPS49.kwg")?, false)?;
            writeln!(
                std::io::stdout(),
                "{:?} for rereading OSPS49.kwg",
                t0.elapsed()
            )?;
            let t0 = std::time::Instant::now();
            std::fs::write(
                "lexbin/OSPS49.dawg",
                lexport::to_macondo(
                    &kwg,
                    &polish_alphabet,
                    "OSPS49",
                    lexport::MacondoFormat::Dawg,
                )?,
            )?;
            writeln!(
                std::io::stdout(),
                "{:?} for exporting OSPS49 dawg",
                t0.elapsed()
            )?;
            let t0 = std::time::Instant::now();
            std::fs::write(
                "lexbin/OSPS49.gaddag",
                lexport::to_macondo(
                    &kwg,
                    &polish_alphabet,
                    "OSPS49",
                    lexport::MacondoFormat::Gaddag,
                )?,
            )?;
            writeln!(
                std::io::stdout(),
                "{:?} for exporting OSPS49 gaddag",
                t0.elapsed()
            )?;
        }
    }

    if true {
        // this reads the files again, but this code is temporary
        let v_csw24 = read_machine_words(
            &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
            &std::fs::read_to_string("lexsrc/CSW24.txt")?,
        )?;
        let v_nwl23 = read_machine_words(
            &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
            &std::fs::read_to_string("lexsrc/NWL23.txt")?,
        )?;
        let v_ecwl = read_machine_words(
            &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
            &std::fs::read_to_string("lexsrc/ECWL.txt")?,
        )?;
        let mut v = Vec::<bites::Bites>::new();
        v.extend_from_slice(&v_csw24);
        v.extend_from_slice(&v_nwl23);
        v.extend_from_slice(&v_ecwl);
        v.sort_unstable();
        v.dedup();
        let v = v.into_boxed_slice();
        let v_bits_bytes = v.len().div_ceil(8);
        let mut v_csw24_bits = vec![0u8; v_bits_bytes];
        let mut v_nwl23_bits = vec![0u8; v_bits_bytes];
        let mut v_ecwl_bits = vec![0u8; v_bits_bytes];
        let mut p_csw24 = v_csw24.len();
        let mut p_nwl23 = v_nwl23.len();
        let mut p_ecwl = v_ecwl.len();
        for i in (0..v.len()).rev() {
            if p_csw24 > 0 && v[i] == v_csw24[p_csw24 - 1] {
                v_csw24_bits[i / 8] |= 1 << (i % 8);
                p_csw24 -= 1;
            }
            if p_nwl23 > 0 && v[i] == v_nwl23[p_nwl23 - 1] {
                v_nwl23_bits[i / 8] |= 1 << (i % 8);
                p_nwl23 -= 1;
            }
            if p_ecwl > 0 && v[i] == v_ecwl[p_ecwl - 1] {
                v_ecwl_bits[i / 8] |= 1 << (i % 8);
                p_ecwl -= 1;
            }
        }
        std::fs::write(
            "lexbin/allgdw.kwg",
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &v,
            )?,
        )?;
        std::fs::write("lexbin/all-CSW24.kwi", v_csw24_bits)?;
        std::fs::write("lexbin/all-NWL23.kwi", v_nwl23_bits)?;
        std::fs::write("lexbin/all-ECWL.kwi", v_ecwl_bits)?;

        let english_alphabet = alphabet::make_english_alphabet();
        let mut word_prob = prob::WordProbability::new(&english_alphabet);
        let mut max_len = 0;
        let mut tmp_vec = Vec::new();
        let for_sorting = v
            .iter()
            .map(|word| {
                tmp_vec.clear();
                tmp_vec.extend_from_slice(word);
                tmp_vec.sort_unstable();
                let alphagram: bites::Bites = tmp_vec[..].into();
                max_len = max_len.max(word.len());
                (alphagram, word_prob.word_draw_ways(word))
            })
            .collect::<Box<_>>();
        let mut iter_indexes = (0..u32::try_from(v.len())?).collect::<Box<_>>();
        // sort by probability descending, then by alphagram ascending,
        // then by raw index (v is already sorted)
        iter_indexes.sort_unstable_by(|&a_idx, &b_idx| {
            for_sorting[b_idx as usize]
                .1
                .cmp(&for_sorting[a_idx as usize].1)
                .then_with(|| {
                    for_sorting[a_idx as usize]
                        .0
                        .cmp(&for_sorting[b_idx as usize].0)
                        .then_with(|| a_idx.cmp(&b_idx))
                })
        });
        // assign probability indexes by length
        // 32-bit may be overkill, no length has more than 64k words yet
        let mut assigned_indexes = vec![0u32; max_len + 1];
        let mut output_probability_indexes = vec![0u32; v.len()];
        for &idx in iter_indexes.iter() {
            let len = v[idx as usize].len();
            assigned_indexes[len] += 1;
            output_probability_indexes[idx as usize] = assigned_indexes[len];
            //println!(
            //    "[{}] {:?} (len={} alpha={:?} wp={}) index={}",
            //    idx,
            //    v[idx as usize],
            //    len,
            //    for_sorting[idx as usize].0,
            //    for_sorting[idx as usize].1,
            //    output_probability_indexes[idx as usize]
            //);
        }
        let mut v_probability_indexes = vec![0u8; output_probability_indexes.len() * 4];
        let mut w = 0;
        for val in output_probability_indexes {
            v_probability_indexes[w..w + 4].copy_from_slice(&val.to_le_bytes());
            w += 4;
        }
        std::fs::write("lexbin/all-probidx.kwp", v_probability_indexes)?;
    }

    if true {
        // proof-of-concept
        let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read("lexbin/allgdw.kwg")?, false)?;
        let word_counts = kwg.count_dawg_words_alloc()?;
        // because dawg do not need gaddag nodes
        writeln!(
            std::io::stdout(),
            "only counting {} {}",
            word_counts.len(),
            text::plural(&word_counts.len(), "node", "nodes")
        )?;
        let v_csw24_bits = std::fs::read("lexbin/all-CSW24.kwi")?;
        let v_nwl23_bits = std::fs::read("lexbin/all-NWL23.kwi")?;
        let v_ecwl_bits = std::fs::read("lexbin/all-ECWL.kwi")?;
        let v_probability_indexes = std::fs::read("lexbin/all-probidx.kwp")?;
        let mut out_vec = Vec::new();
        let dawg_root = kwg.node(0)?.arc_index();
        let english_alphabet = alphabet::make_english_alphabet();
        let mut word_prob = prob::WordProbability::new(&english_alphabet);
        // the indexes right-aligned, as wide as the last
        let width = format!("{}", word_counts[dawg_root as usize].saturating_sub(1)).len();
        for i in 0..word_counts[dawg_root as usize] {
            out_vec.clear();
            kwg.get_word_by_index(&word_counts, dawg_root, i, |v| {
                out_vec.push(v);
            })?;
            let j = kwg.get_word_index(&word_counts, dawg_root, &out_vec)?;
            write!(std::io::stdout(), "{i:width$} {j:width$} {out_vec:?}")?;
            let byte_index = j as usize / 8;
            let bit = 1 << (j as usize % 8);
            if v_csw24_bits[byte_index] & bit != 0 {
                write!(std::io::stdout(), " CSW24")?;
            }
            if v_nwl23_bits[byte_index] & bit != 0 {
                write!(std::io::stdout(), " NWL23")?;
            }
            if v_ecwl_bits[byte_index] & bit != 0 {
                write!(std::io::stdout(), " ECWL")?;
            }
            write!(
                std::io::stdout(),
                " wp={}",
                word_prob.word_draw_ways(&out_vec)
            )?;
            write!(
                std::io::stdout(),
                " pi={}",
                u32::from_le_bytes(
                    v_probability_indexes[i as usize * 4..i as usize * 4 + 4]
                        .try_into()
                        .unwrap()
                )
            )?;
            writeln!(std::io::stdout())?;
            assert_eq!(i, j);
        }
    }

    std::fs::write(
        "lexbin/volost.kwg",
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &read_machine_words(
                &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                "VOLOST\nVOLOSTS",
            )?,
        )?,
    )?;
    std::fs::write(
        "lexbin/empty.kwg",
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &read_machine_words(
                &alphabet::AlphabetReader::new_for_words(&alphabet::make_english_alphabet()),
                "",
            )?,
        )?,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[inline]
    fn trim_takes_a_min_len_past_the_max_len() {
        let dir = format!(
            "{}/target/trim_lengths-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let (input, out) = (format!("{dir}/words"), format!("{dir}/kept"));
        std::fs::write(&input, "QI\nQUA\n").unwrap();
        do_task(
            &Task::Trim(Trim {
                input: input.clone(),
                out: out.clone(),
                min_length: Some(4),
                max_length: Some(3),
                csv: false,
                column: None,
                header: 0,
            }),
            || Ok(alphabet::make_english_alphabet()),
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "");
        std::fs::remove_file(&input).unwrap();
        std::fs::remove_file(&out).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    #[inline]
    fn trim_keeps_the_words_whose_tiles_fit() {
        let english = alphabet::make_english_alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(&english);
        let words = "QI\nQUA\nQUIZ definition\n\nQUIZZED\n";
        assert_eq!(
            trim_words(&reader, words, 3, 4).unwrap(),
            "QUA\nQUIZ definition\n"
        );
        assert_eq!(trim_words(&reader, words, 0, 2).unwrap(), "QI\n");
        assert_eq!(trim_words(&reader, words, 4, 3).unwrap(), "");
        assert!(trim_words(&reader, "A#\n", 0, 9).is_err());
        // a comma ends no word: a csv takes --csv
        assert!(trim_words(&reader, "QI,5\n", 0, 9).is_err());
        // tiles, not chars: [CH], also written 1, is one spanish tile
        let spanish = alphabet::make_spanish_alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(&spanish);
        assert_eq!(
            trim_words(&reader, "[CH]E\nCHE\n1E\n", 2, 2).unwrap(),
            "[CH]E\n1E\n"
        );
    }

    // classic Mac endings, a lone "\r" (Excel for Mac's "CSV (Macintosh)"
    // writes them), read as the same lines: once they were one line, whose
    // first word was kept and the rest dropped
    #[test]
    #[inline]
    fn a_word_list_reads_the_same_whatever_its_line_endings() {
        let english = alphabet::make_english_alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(&english);
        let want = parse_machine_words(&reader, "QI\nQUA def\nZA\n").unwrap();
        assert_eq!(want.len(), 3);
        for words in [
            "QI\r\nQUA def\r\nZA\r\n",
            "QI\rQUA def\rZA\r",
            "QI\rQUA def\r\nZA",
        ] {
            assert_eq!(
                parse_machine_words(&reader, words).unwrap(),
                want,
                "{words:?}"
            );
            assert_eq!(
                trim_words(&reader, words, 0, 9).unwrap(),
                "QI\nQUA def\nZA\n",
                "{words:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn trim_keeps_the_csv_records_whose_column_fits() {
        let english = alphabet::make_english_alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(&english);
        let trim = |input: &str, column, header, min_len, max_len| {
            let mut out = Vec::new();
            trim_csv(
                &reader,
                input.as_bytes(),
                &mut out,
                column,
                header,
                min_len,
                max_len,
            )
            .map(|()| String::from_utf8(out).unwrap())
        };
        // a summary's total line holds no tiles; a quoted leave counts
        // unquoted
        let leaves = ",0.5,7\n?,25.1\n\"QU\",-3\nAEINST,30\n";
        assert_eq!(trim(leaves, 0, 0, 0, 2).unwrap(), ",0.5,7\n?,25.1\nQU,-3\n");
        assert_eq!(trim(leaves, 0, 0, 2, 2).unwrap(), "QU,-3\n");
        assert_eq!(trim(leaves, 0, 1, 2, 2).unwrap(), ",0.5,7\nQU,-3\n");
        // playability and probability records: the word is the first field
        let words = "QI,773.0,824\nQUA,1.5,2\nQI,2,9,1,1\n";
        assert_eq!(trim(words, 0, 0, 3, 3).unwrap(), "QUA,1.5,2\n");
        assert!(trim("A#,1\n", 0, 0, 0, 9).is_err());
        // the tiles in another field, after a header kept as it is
        let ranked = "rank,word\n1,QI\n2,QUA\n3,\"ZA\"\n";
        assert_eq!(trim(ranked, 1, 1, 2, 2).unwrap(), "rank,word\n1,QI\n3,ZA\n");
        // without the header kept, it is judged as tiles: WORD has four
        assert_eq!(trim(ranked, 1, 0, 4, 4).unwrap(), "rank,word\n");
        assert!(trim("QI\n", 1, 0, 0, 9).is_err());
    }

    #[test]
    #[inline]
    fn a_leave_value_is_a_number_a_leave_table_holds() {
        assert_eq!(leave_value("QU", "-3.5").unwrap(), -3.5);
        let held = |v: f32| {
            let milli = (f64::from(v) * f64::from(equity::SCALE)).round();
            let least = i64::MIN as f64;
            (least..-least).contains(&milli) && i32::try_from(milli as i64).is_ok()
        };
        for (value, ok) in [
            ("-2147483.648", false),
            ("2147483.5", true),
            ("2147483.648", false),
            ("-2147484", false),
            ("1e37", false),
        ] {
            assert_eq!(leave_value("QU", value).is_ok(), ok, "{value:?}");
            assert_eq!(held(f32::from_str(value).unwrap()), ok, "{value:?}");
        }
        let edge = 2_147_483_648.0 / equity::SCALE as f32;
        for edge in [edge, -edge] {
            for step in -64..=64 {
                let v = f32::from_bits(edge.to_bits().wrapping_add_signed(step));
                assert_eq!(leave_value("QU", &v.to_string()).is_ok(), held(v), "{v}");
            }
        }
        for value in ["nan", "NaN", "inf", "-inf", "infinity"] {
            assert!(leave_value("QU", value).is_err(), "{value:?}");
        }
    }
}
