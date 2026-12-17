// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::{
    alphabet, alphagram, bites, error, fash, klv, kwg, movegen, prob, racks, stats, text, woadwage,
};

use kwg::{read_le_u16, read_le_u32};
use std::fmt::Write;
use std::io::Write as _;
use std::str::FromStr;

trait WgReader {
    fn tile(&self, bytes: &[u8], idx: usize) -> u8;
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool;
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool;
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize;
    fn len(&self, bytes: &[u8]) -> usize;
}

// a .dwg: four bytes a node, the arc index in the low 22 bits, the end and
// accepts flags above it, and the tile, a letter's own code, in the high byte;
// its tiles are past kbwg's 6 bits, so the file is walked as it is
struct ZyzzyvaReader {}

impl WgReader for ZyzzyvaReader {
    #[inline(always)]
    fn tile(&self, bytes: &[u8], idx: usize) -> u8 {
        bytes[(idx * 4) + 3]
    }

    #[inline(always)]
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 4) + 2] & 0x80 != 0
    }

    #[inline(always)]
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 4) + 2] & 0x40 != 0
    }

    #[inline(always)]
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize {
        (((bytes[(idx * 4) + 2] & 0x3f) as usize) << 16)
            | ((bytes[(idx * 4) + 1] as usize) << 8)
            | (bytes[idx * 4] as usize)
    }

    #[inline(always)]
    fn len(&self, bytes: &[u8]) -> usize {
        bytes.len() / 4
    }
}

struct KbwgReader {}

impl WgReader for KbwgReader {
    #[inline(always)]
    fn tile(&self, bytes: &[u8], idx: usize) -> u8 {
        bytes[idx * 4] & 0x3f
    }

    #[inline(always)]
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[idx * 4] & 0x80 != 0
    }

    #[inline(always)]
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[idx * 4] & 0x40 != 0
    }

    #[inline(always)]
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize {
        ((bytes[(idx * 4) + 3] as usize) << 16)
            | ((bytes[(idx * 4) + 2] as usize) << 8)
            | (bytes[(idx * 4) + 1] as usize)
    }

    #[inline(always)]
    fn len(&self, bytes: &[u8]) -> usize {
        bytes.len() / 4
    }
}

struct LexpertReader {}

impl WgReader for LexpertReader {
    #[inline(always)]
    fn tile(&self, bytes: &[u8], idx: usize) -> u8 {
        (bytes[(idx * 4) + 0x43] << 2) | (bytes[(idx * 4) + 0x42] >> 6)
    }

    #[inline(always)]
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 4) + 0x43] & 0x40 != 0
    }

    #[inline(always)]
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 4) + 0x43] & 0x80 != 0
    }

    #[inline(always)]
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize {
        (((bytes[(idx * 4) + 0x42] & 0x3f) as usize) << 16)
            | ((bytes[(idx * 4) + 0x41] as usize) << 8)
            | (bytes[(idx * 4) + 0x40] as usize)
    }

    #[inline(always)]
    fn len(&self, bytes: &[u8]) -> usize {
        (bytes.len() - 0x40) / 4
    }
}

struct QuackleReader {
    offset: usize,
}

impl WgReader for QuackleReader {
    #[inline(always)]
    fn tile(&self, bytes: &[u8], idx: usize) -> u8 {
        (bytes[(idx * 7 + self.offset) + 3] & 0x3f) + 1
    }

    #[inline(always)]
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 7 + self.offset) + 4] != 0
            || bytes[(idx * 7 + self.offset) + 5] != 0
            || bytes[(idx * 7 + self.offset) + 6] != 0
    }

    #[inline(always)]
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 7 + self.offset) + 3] & 0x40 != 0
    }

    #[inline(always)]
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize {
        ((bytes[idx * 7 + self.offset] as usize) << 16)
            | ((bytes[(idx * 7 + self.offset) + 1] as usize) << 8)
            | (bytes[(idx * 7 + self.offset) + 2] as usize)
    }

    #[inline(always)]
    fn len(&self, bytes: &[u8]) -> usize {
        (bytes.len() - self.offset) / 7
    }
}

struct QuackleSmallReader {
    offset: usize,
}

impl WgReader for QuackleSmallReader {
    #[inline(always)]
    fn tile(&self, bytes: &[u8], idx: usize) -> u8 {
        (bytes[(idx * 7 + self.offset) + 3] & 0x3f) + 1
    }

    #[inline(always)]
    fn accepts(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 7 + self.offset) + 3] & 0x80 != 0
    }

    #[inline(always)]
    fn is_end(&self, bytes: &[u8], idx: usize) -> bool {
        bytes[(idx * 7 + self.offset) + 3] & 0x40 != 0
    }

    #[inline(always)]
    fn arc_index(&self, bytes: &[u8], idx: usize) -> usize {
        ((bytes[idx * 7 + self.offset] as usize) << 16)
            | ((bytes[(idx * 7 + self.offset) + 1] as usize) << 8)
            | (bytes[(idx * 7 + self.offset) + 2] as usize)
    }

    #[inline(always)]
    fn len(&self, bytes: &[u8]) -> usize {
        (bytes.len() - self.offset) / 7
    }
}

trait AlphabetLabel {
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()>;

    #[inline(always)]
    fn is_verbatim() -> bool {
        false
    }
}

struct WolgesAlphabetLabel<'a> {
    alphabet: &'a alphabet::Alphabet,
}

impl AlphabetLabel for WolgesAlphabetLabel<'_> {
    #[inline(always)]
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()> {
        s.push_str(self.alphabet.of_board(tile).ok_or("invalid tile")?);
        Ok(())
    }
}

struct WolgesAlphabetLabelAllowBlank<'a> {
    alphabet: &'a alphabet::Alphabet,
}

impl AlphabetLabel for WolgesAlphabetLabelAllowBlank<'_> {
    #[inline(always)]
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()> {
        s.push_str(self.alphabet.of_rack(tile).ok_or("invalid tile")?);
        Ok(())
    }
}

struct LexpertAlphabetLabel {}

impl AlphabetLabel for LexpertAlphabetLabel {
    #[inline(always)]
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()> {
        s.push(tile as char);
        Ok(())
    }

    #[inline(always)]
    fn is_verbatim() -> bool {
        true
    }
}

struct QuackleAlphabetLabel<'a> {
    alpha: &'a [&'a str],
}

impl AlphabetLabel for QuackleAlphabetLabel<'_> {
    #[inline(always)]
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()> {
        s.push_str(self.alpha.get((tile - 1) as usize).ok_or("invalid tile")?);
        Ok(())
    }
}

struct QuackleLeavesAlphabetLabel {}

impl AlphabetLabel for QuackleLeavesAlphabetLabel {
    #[inline(always)]
    fn label(&self, s: &mut String, tile: u8) -> error::Returns<()> {
        if tile == 0 {
            s.push(1 as char);
        } else if (1..=26).contains(&tile) {
            s.push((tile + 4) as char);
        } else {
            return Err("invalid tile".into());
        }
        Ok(())
    }
}

// the graph iter_dawg walks: its bytes through a reader, from one arc index,
// each tile labeled by a, and a blank as blank_str
struct DawgSource<'a, A: AlphabetLabel, R: WgReader> {
    a: &'a A,
    r: &'a R,
    b: &'a [u8],
    initial_idx: usize,
    blank_str: Option<&'a str>,
}

#[inline]
fn iter_dawg<
    F: FnMut(&str) -> error::Returns<()>,
    In: FnMut(u8) -> error::Returns<Option<u8>>,
    Out: FnMut(u8) -> error::Returns<()>,
    A: AlphabetLabel,
    R: WgReader,
>(
    DawgSource {
        a,
        r,
        b,
        initial_idx,
        blank_str,
    }: DawgSource<'_, A, R>,
    accepts: &mut F,
    on_in: &mut In,
    on_out: &mut Out,
) -> error::Returns<()> {
    struct Env<
        'a,
        F: FnMut(&str) -> error::Returns<()>,
        In: FnMut(u8) -> error::Returns<Option<u8>>,
        Out: FnMut(u8) -> error::Returns<()>,
        A: AlphabetLabel,
        R: WgReader,
    > {
        a: &'a A,
        r: &'a R,
        b: &'a [u8],
        s: &'a mut String,
        blank_str: Option<&'a str>,
        accepts: &'a mut F,
        on_in: &'a mut In,
        on_out: &'a mut Out,
        runs_on_path: Vec<bool>,
    }
    fn iter<
        F: FnMut(&str) -> error::Returns<()>,
        In: FnMut(u8) -> error::Returns<Option<u8>>,
        Out: FnMut(u8) -> error::Returns<()>,
        A: AlphabetLabel,
        R: WgReader,
    >(
        env: &mut Env<'_, F, In, Out, A, R>,
        first_p: usize,
    ) -> error::Returns<()> {
        // a run entered again before the walk leaves it is a loop
        match env.runs_on_path.get_mut(first_p) {
            None => return Err("out of bounds".into()),
            Some(true) => {
                return Err(format!("the word graph loops back to node {first_p}").into());
            }
            Some(on_path) => *on_path = true,
        }
        let l = env.s.len();
        let mut prev_tile = 0u8;
        let mut took_any = false;
        loop {
            let mut p = first_p;
            let mut next_p = !0usize;
            loop {
                if p >= env.r.len(env.b) {
                    return Err("out of bounds".into());
                }
                let t = env.r.tile(env.b, p);
                if (!took_any || t > prev_tile) && (next_p == !0 || t < env.r.tile(env.b, next_p)) {
                    next_p = p;
                }
                if env.r.is_end(env.b, p) {
                    break;
                }
                p += 1;
            }
            if next_p == !0 {
                break;
            }
            let p = next_p;
            let t = env.r.tile(env.b, p);
            prev_tile = t;
            took_any = true;
            if A::is_verbatim() {
                env.a.label(env.s, t)?;
            } else if t == 0 {
                env.s.push_str(env.blank_str.ok_or("invalid tile")?);
            } else if t & 0x80 == 0 {
                env.a.label(env.s, t)?;
            } else {
                return Err("invalid tile".into());
            }
            if let Some(b) = (env.on_in)(t)? {
                if env.r.accepts(env.b, p) {
                    (env.accepts)(env.s)?;
                }
                if env.r.arc_index(env.b, p) != 0 {
                    iter(env, env.r.arc_index(env.b, p))?;
                }
                (env.on_out)(b)?;
            }
            env.s.truncate(l);
        }
        env.runs_on_path[first_p] = false;
        Ok(())
    }
    // an arc of 0 is no list: the graph holds no words there
    if initial_idx == 0 {
        return Ok(());
    }
    if initial_idx >= r.len(b) {
        return Err("out of bounds".into());
    }
    iter(
        &mut Env {
            a,
            r,
            b,
            s: &mut String::new(),
            blank_str,
            accepts,
            on_in,
            on_out,
            runs_on_path: vec![false; r.len(b)],
        },
        initial_idx,
    )
}

static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// support "-" to mean stdout.
#[inline]
fn use_writer(filename: &str) {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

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

// slower than std::fs::read because it cannot preallocate the correct size.
fn read_to_end(reader: &mut Box<dyn std::io::Read>) -> Result<Vec<u8>, std::io::Error> {
    let mut v = Vec::new();
    reader.read_to_end(&mut v)?;
    Ok(v)
}

// adjusted from main_build read_machine_words.
#[inline]
fn read_machine_words_sorted_by_length(
    alphabet_reader: &alphabet::AlphabetReader,
    giant_string: &str,
) -> error::Returns<Box<[bites::Bites]>> {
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
                wolges::return_error!(format!("invalid tile after {v:?} in {s:?}"));
            }
        }
        machine_words.push(v[..].into());
    }
    machine_words.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    machine_words.dedup();
    Ok(machine_words.into_boxed_slice())
}

// copied from main_build.
// slower than std::fs::read_to_string because it cannot preallocate the correct size.
fn read_to_string(reader: &mut Box<dyn std::io::Read>) -> Result<String, std::io::Error> {
    let mut s = String::new();
    reader.read_to_string(&mut s)?;
    Ok(s)
}

#[inline(always)]
fn default_in(_b: u8) -> error::Returns<Option<u8>> {
    Ok(Some(_b))
}

#[inline(always)]
fn default_out(_b: u8) -> error::Returns<()> {
    Ok(())
}

#[inline(always)]
fn read_le_u96(bytes: &[u8], p: usize) -> u128 {
    u128::from(read_le_u32(bytes, p))
        | (u128::from(read_le_u32(bytes, p + 4)) << 32)
        | (u128::from(read_le_u32(bytes, p + 8)) << 64)
}

#[inline(always)]
fn read_le_u128_full(bytes: &[u8], p: usize) -> u128 {
    read_le_u96(bytes, p) | (u128::from(read_le_u32(bytes, p + 12)) << 96)
}

#[inline(always)]
fn wmp_read_bit_rack(
    bytes: &[u8],
    p: usize,
    wmp_ver: u8,
    num_buckets: u32,
    bucket_idx: u32,
) -> u128 {
    if wmp_ver < 3 {
        let quotient = read_le_u96(bytes, p);
        quotient * u128::from(num_buckets) + u128::from(bucket_idx)
    } else {
        read_le_u128_full(bytes, p)
    }
}

// inlining it slows the dump
#[inline(never)]
fn check_wmp_buckets(
    bytes: &[u8],
    ofs: usize,
    num_buckets: u32,
    num_entries: u32,
) -> error::Returns<()> {
    let mut prev = 0;
    for i in 0..=num_buckets as usize {
        let idx = read_le_u32(bytes, ofs + i * 4);
        if idx < prev || (i == 0 && idx != 0) || (i == num_buckets as usize && idx != num_entries) {
            return Err("invalid buckets".into());
        }
        prev = idx;
    }
    Ok(())
}

#[inline(always)]
fn check_wmp_run(
    initial_ofs: u32,
    num_elts: u32,
    width: usize,
    section_len: usize,
) -> error::Returns<()> {
    if u64::from(initial_ofs) + u64::from(num_elts) * width as u64 > section_len as u64 {
        return Err("an entry's words run past their section".into());
    }
    Ok(())
}

struct KlvParts<'a> {
    kwg_bytes: &'a [u8],
    r: usize,
    lv_len: usize,
    is_klv2: bool,
}

#[inline(always)]
fn parse_klv(klv_bytes: &[u8]) -> error::Returns<KlvParts<'_>> {
    if klv_bytes.len() < 4 {
        return Err("out of bounds".into());
    }
    let kwg_bytes_len = (read_le_u32(klv_bytes, 0) as usize) * 4;
    let r = 4;
    if klv_bytes.len() < r + kwg_bytes_len + 4 {
        return Err("out of bounds".into());
    }
    let kwg_bytes = &klv_bytes[r..r + kwg_bytes_len];
    let r = r + kwg_bytes_len;
    let lv_len = read_le_u32(klv_bytes, r) as usize;
    let r = r + 4;
    let is_klv2 = klv_bytes.len() >= r + lv_len * 4;
    Ok(KlvParts {
        kwg_bytes,
        r,
        lv_len,
        is_klv2,
    })
}

// a leave table read here raw is first loaded by the library, which refuses
// one that is cut short, is sized wrong, or loops, one with too few or too
// many values for its leaves, and one with a value a leave cannot hold; the
// copy it loads, its leaves' graph repacked into kbwg's layout, is the one
// read walks
#[inline(always)]
fn check_klv(klv_bytes: &[u8], alphabet: Option<&alphabet::Alphabet>) -> error::Returns<Vec<u8>> {
    let mut repacked = klv_bytes.to_vec();
    klv::repack_in_place::<kwg::Node22, kwg::Node24>(&mut repacked)?;
    let klv = klv::Klv::<kwg::Node24>::from_bytes_alloc(&repacked)?;
    if let Some(alphabet) = alphabet
        && !klv.fits_alphabet(alphabet.len())
    {
        return Err(format!("the leaves have tiles past these tiles' {}", alphabet.len()).into());
    }
    Ok(repacked)
}

#[inline(always)]
fn read_leave_value(klv_bytes: &[u8], r: &mut usize, is_klv2: bool) -> error::Returns<f32> {
    if is_klv2 && klv_bytes.len() >= *r + 4 {
        let v = f32::from_bits(read_le_u32(klv_bytes, *r));
        *r += 4;
        Ok(v)
    } else if !is_klv2 && klv_bytes.len() >= *r + 2 {
        let v = f32::from(read_le_u16(klv_bytes, *r) as i16) * (1.0 / 256.0);
        *r += 2;
        Ok(v)
    } else {
        Err("missing leaves".into())
    }
}

#[inline]
fn do_wg_check(
    kwg_bytes: &[u8],
    words: &[String],
    alphabet: &alphabet::Alphabet,
) -> error::Returns<()> {
    let alphabet_reader = &alphabet::AlphabetReader::new_for_words(alphabet);
    let reader = &KbwgReader {};
    let mut not_found = false;
    for word in words {
        let sb = &word.as_bytes();
        let mut p = 0;
        let mut ix = 0;
        while ix < sb.len() {
            if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                if !not_found {
                    p = reader.arc_index(kwg_bytes, p);
                    if p > 0 {
                        loop {
                            if reader.tile(kwg_bytes, p) == tile {
                                break;
                            }
                            if reader.is_end(kwg_bytes, p) {
                                not_found = true;
                                break;
                            }
                            p += 1;
                        }
                    } else {
                        not_found = true;
                    }
                }
                ix = end_ix;
            } else {
                return Err("invalid tile".into());
            }
        }
        if !not_found && (ix == 0 || (p != 0 && !reader.accepts(kwg_bytes, p))) {
            not_found = true;
        }
    }
    writeln!(
        std::io::stdout(),
        "{}",
        if not_found {
            "Play is NOT acceptable"
        } else {
            "Play is Acceptable"
        }
    )?;
    Ok(())
}

// the tiles as the board labels them, a + before the tile at first_len, where
// the second of two joined words starts
#[inline]
fn write_joined(
    out: &mut impl std::io::Write,
    alphabet: &alphabet::Alphabet,
    tiles: &[u8],
    first_len: usize,
) -> error::Returns<()> {
    for (k, &tile) in tiles.iter().enumerate() {
        if k == first_len {
            out.write_all(b"+")?;
        }
        out.write_all(alphabet.of_board(tile).ok_or("invalid tile")?.as_bytes())?;
    }
    Ok(())
}

enum AnagramMode {
    Sub,
    Exact,
    Super,
}

#[inline]
fn do_wg_anagram(
    kwg_bytes: &[u8],
    out: &str,
    rack_str: &str,
    alphabet: &alphabet::Alphabet,
    mode: AnagramMode,
) -> error::Returns<()> {
    let alphabet_reader = &alphabet::AlphabetReader::new_for_racks(alphabet);
    let reader = &KbwgReader {};
    let mut rack = vec![0; alphabet.len().into()];
    let mut given_num_tiles = 0usize;
    let sb = &rack_str.as_bytes();
    let mut ix = 0;
    while ix < sb.len() {
        if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
            rack[tile as usize] += 1;
            given_num_tiles += 1;
            ix = end_ix;
        } else {
            return Err("invalid tile".into());
        }
    }
    let rack_cell = std::cell::RefCell::new(rack);
    let num_tiles = std::sync::atomic::AtomicUsize::new(0);
    let mut ret = String::new();
    iter_dawg(
        DawgSource {
            a: &WolgesAlphabetLabel { alphabet },
            r: reader,
            b: kwg_bytes,
            initial_idx: reader.arc_index(kwg_bytes, 0),
            blank_str: None,
        },
        &mut |s: &str| {
            let dominated = match mode {
                AnagramMode::Sub => false,
                AnagramMode::Exact | AnagramMode::Super => {
                    num_tiles.load(std::sync::atomic::Ordering::Relaxed) != given_num_tiles
                }
            };
            if !dominated {
                ret.push_str(s);
                ret.push('\n');
            }
            Ok(())
        },
        &mut |b: u8| {
            let mut rack = rack_cell.borrow_mut();
            if rack[b as usize] > 0 {
                rack[b as usize] -= 1;
                if !matches!(mode, AnagramMode::Sub) {
                    num_tiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(Some(b))
            } else if rack[0] > 0 {
                rack[0] -= 1;
                if !matches!(mode, AnagramMode::Sub) {
                    num_tiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(Some(0))
            } else {
                match mode {
                    AnagramMode::Sub | AnagramMode::Exact => Ok(None),
                    AnagramMode::Super => Ok(Some(0xff)),
                }
            }
        },
        &mut |b: u8| {
            match mode {
                AnagramMode::Sub => {
                    rack_cell.borrow_mut()[b as usize] += 1;
                }
                AnagramMode::Exact => {
                    rack_cell.borrow_mut()[b as usize] += 1;
                    num_tiles.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                }
                AnagramMode::Super => {
                    if b != 0xff {
                        rack_cell.borrow_mut()[b as usize] += 1;
                        num_tiles.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            Ok(())
        },
    )?;
    write_out(out, ret.as_bytes())?;
    Ok(())
}

#[inline]
fn wg_anagram(
    graph_file: &WordGraph,
    out: &str,
    rack_str: &str,
    alphabet: &alphabet::Alphabet,
    mode: AnagramMode,
) -> error::Returns<()> {
    do_wg_anagram(
        &graph_file.load(Some(alphabet))?,
        out,
        rack_str,
        alphabet,
        mode,
    )
}

#[inline]
fn dump_dawg<R: WgReader, A: AlphabetLabel>(
    out: &str,
    label: &A,
    reader: &R,
    bytes: &[u8],
    initial_arc_index: usize,
    blank_str: Option<&str>,
) -> error::Returns<()> {
    let mut ret = String::new();
    iter_dawg(
        DawgSource {
            a: label,
            r: reader,
            b: bytes,
            initial_idx: initial_arc_index,
            blank_str,
        },
        &mut |s: &str| {
            ret.push_str(s);
            ret.push('\n');
            Ok(())
        },
        &mut default_in,
        &mut default_out,
    )?;
    write_out(out, ret.as_bytes())?;
    Ok(())
}

#[inline]
fn do_klv_anagram(
    klv_path: &str,
    out: &str,
    rack_str: &str,
    alphabet: &alphabet::Alphabet,
    mode: AnagramMode,
) -> error::Returns<()> {
    let alphabet_reader = &alphabet::AlphabetReader::new_for_racks(alphabet);
    let klv_bytes = &check_klv(&read_to_end(&mut make_reader(klv_path)?)?, Some(alphabet))?;
    let reader = &KbwgReader {};
    let parts = parse_klv(klv_bytes)?;
    let kwg_bytes = parts.kwg_bytes;
    let mut r = parts.r;
    let is_klv2 = parts.is_klv2;
    let mut rack = vec![0; alphabet.len().into()];
    let mut given_num_tiles = 0usize;
    let sb = &rack_str.as_bytes();
    let mut ix = 0;
    while ix < sb.len() {
        if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
            rack[tile as usize] += 1;
            given_num_tiles += 1;
            ix = end_ix;
        } else {
            return Err("invalid tile".into());
        }
    }
    let rack_cell = std::cell::RefCell::new(rack);
    let num_tiles = std::sync::atomic::AtomicUsize::new(0);
    let num_unspecified = std::sync::atomic::AtomicUsize::new(0);
    let mut csv_out = csv::Writer::from_writer(make_writer(out)?);
    let mut value_text = String::new();
    iter_dawg(
        DawgSource {
            a: &WolgesAlphabetLabel { alphabet },
            r: reader,
            b: kwg_bytes,
            initial_idx: reader.arc_index(kwg_bytes, 0),
            blank_str: alphabet.of_rack(0),
        },
        &mut |s: &str| {
            let leave_value = read_leave_value(klv_bytes, &mut r, is_klv2)?;
            let dominated = match mode {
                AnagramMode::Sub => num_unspecified.load(std::sync::atomic::Ordering::Relaxed) != 0,
                AnagramMode::Exact => {
                    num_tiles.load(std::sync::atomic::Ordering::Relaxed) != given_num_tiles
                        || num_unspecified.load(std::sync::atomic::Ordering::Relaxed) != 0
                }
                AnagramMode::Super => {
                    num_tiles.load(std::sync::atomic::Ordering::Relaxed) != given_num_tiles
                }
            };
            if !dominated {
                klv::value_text_into(leave_value, &mut value_text);
                csv_out.serialize((s, &value_text))?;
            }
            Ok(())
        },
        &mut |b: u8| {
            let mut rack = rack_cell.borrow_mut();
            if rack[b as usize] > 0 {
                rack[b as usize] -= 1;
                if !matches!(mode, AnagramMode::Sub) {
                    num_tiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(Some(b))
            } else {
                if !matches!(mode, AnagramMode::Super) {
                    num_unspecified.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(Some(0xff))
            }
        },
        &mut |b: u8| {
            if b != 0xff {
                let mut rack = rack_cell.borrow_mut();
                rack[b as usize] += 1;
                if !matches!(mode, AnagramMode::Sub) {
                    num_tiles.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else if !matches!(mode, AnagramMode::Super) {
                num_unspecified.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        },
    )?;
    if r != klv_bytes.len() {
        return Err("too many leaves".into());
    }
    csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
    Ok(())
}

// a rack table's (.krt) header: the rack size, the number of tile kinds, and
// each kind's count in the bag
#[inline]
fn write_krt_header(
    out: &mut impl std::io::Write,
    rack_size: u8,
    counts: &[u8],
) -> error::Returns<()> {
    write!(
        out,
        "rack size {rack_size}\ntile kinds {}\ntile counts",
        counts.len()
    )?;
    for count in counts {
        write!(out, " {count}")?;
    }
    writeln!(out)?;
    Ok(())
}

// a tally's tiles, by their labels.
#[inline]
fn tally_tiles(
    tiles: &mut String,
    tally: &[u8],
    alphabet: &alphabet::Alphabet,
) -> error::Returns<()> {
    tiles.clear();
    for (tile, &count) in (0u8..).zip(tally) {
        for _ in 0..count {
            WolgesAlphabetLabelAllowBlank { alphabet }.label(tiles, tile)?;
        }
    }
    Ok(())
}

// a rack table's header, then a line a rack by rank: its rank, its tiles, its
// subracks, and its order (their leave indices)
#[inline]
fn do_krt(
    krt: &[u8],
    alphabet: &alphabet::Alphabet,
    out: &mut impl std::io::Write,
) -> error::Returns<()> {
    let (rack_size, counts) = racks::RackTable::krt_header(krt);
    write_krt_header(out, rack_size, counts)?;
    let mut rank = 0u64;
    let mut tiles = String::new();
    racks::RackTable::for_each_krt_rack(krt, |tally, order| {
        tally_tiles(&mut tiles, tally, alphabet)?;
        write!(out, "{rank} {tiles} {}", order.len())?;
        for index in order {
            write!(out, " {index}")?;
        }
        writeln!(out)?;
        rank += 1;
        Ok(())
    })
}

#[inline]
fn do_wg_dawg(
    bytes: &[u8],
    out: &str,
    alphabet: &alphabet::Alphabet,
    initial_node_idx: usize,
    blank_str: Option<&str>,
) -> error::Returns<()> {
    let reader = &KbwgReader {};
    if initial_node_idx >= reader.len(bytes) {
        return Err("out of bounds".into());
    }
    dump_dawg(
        out,
        &WolgesAlphabetLabel { alphabet },
        reader,
        bytes,
        reader.arc_index(bytes, initial_node_idx),
        blank_str,
    )
}

#[inline]
fn do_wg_nodes(
    kwg_bytes: &[u8],
    out: &str,
    alphabet: &alphabet::Alphabet,
    blank_str: Option<&str>,
) -> error::Returns<()> {
    let alphabet_label = &WolgesAlphabetLabel { alphabet };
    let reader = &KbwgReader {};
    let kwg_len = reader.len(kwg_bytes);
    let kwg_len_width = format!("{}", kwg_len.saturating_sub(1)).len();
    let mut kwg_pointed_to = vec![false; kwg_len];
    for p in 0..kwg_len {
        kwg_pointed_to[reader.arc_index(kwg_bytes, p)] = true;
    }
    let mut ret = String::new();
    for (p, &p_pointed_to) in kwg_pointed_to.iter().enumerate().take(kwg_len) {
        if p_pointed_to {
            write!(ret, "{p:kwg_len_width$}")?;
        } else {
            write!(ret, "{:kwg_len_width$}", "")?;
        }
        ret.push(' ');
        let t = reader.tile(kwg_bytes, p);
        if t == 0 {
            ret.push_str(blank_str.unwrap_or("@"));
        } else {
            alphabet_label.label(&mut ret, t)?;
        }
        if reader.accepts(kwg_bytes, p) {
            ret.push('*');
        }
        let arc_index = reader.arc_index(kwg_bytes, p);
        if arc_index != 0 {
            write!(ret, " {arc_index:kwg_len_width$}")?;
        }
        if reader.is_end(kwg_bytes, p) {
            ret.push_str(" ends");
        }
        ret.push('\n');
    }
    write_out(out, ret.as_bytes())?;
    Ok(())
}

#[inline]
fn do_wg_prob(kwg_bytes: &[u8], out: &str, alphabet: &alphabet::Alphabet) -> error::Returns<()> {
    let mut word_prob = prob::WordProbability::new(alphabet);
    let word_cell = std::cell::RefCell::new(Vec::new());
    let reader = &KbwgReader {};
    let vec_out_cell = std::cell::RefCell::new(Vec::new());
    // every word, and every word's tiles sorted, one after another, each row
    // holding where its own are
    let (mut words, mut keys) = (String::new(), Vec::new());
    iter_dawg(
        DawgSource {
            a: &WolgesAlphabetLabel { alphabet },
            r: reader,
            b: kwg_bytes,
            initial_idx: reader.arc_index(kwg_bytes, 0),
            blank_str: None,
        },
        &mut |s: &str| {
            let word = word_cell.borrow();
            let this_wp = word_prob.word_draw_ways(&word);
            let mut vec_out = vec_out_cell.borrow_mut();
            let vec_len = vec_out.len();
            let at = words.len();
            words.push_str(s);
            let key = keys.len();
            keys.extend_from_slice(&word);
            keys[key..].sort_unstable();
            let (word_at, key_at) = (at..words.len(), key..keys.len());
            vec_out.push(((word_at, word.len(), this_wp), (key_at, vec_len)));
            Ok(())
        },
        &mut |b: u8| {
            word_cell.borrow_mut().push(b);
            Ok(Some(b))
        },
        &mut |_b: u8| {
            word_cell.borrow_mut().pop();
            Ok(())
        },
    )?;
    let mut vec_out = vec_out_cell.into_inner();
    vec_out.sort_unstable_by(|a, b| {
        a.0.1.cmp(&b.0.1).then_with(|| {
            b.0.2.cmp(&a.0.2).then_with(|| {
                (keys[a.1.0.clone()].cmp(&keys[b.1.0.clone()])).then_with(|| a.1.1.cmp(&b.1.1))
            })
        })
    });
    let mut csv_out = csv::Writer::from_writer(make_writer(out)?);
    let mut last_anagram_key = &keys[..0];
    let mut num_sets = 0;
    let mut num_in_set = 0;
    for ((word_at, len, ways), (key_at, _)) in vec_out {
        let anagram_key = &keys[key_at];
        if last_anagram_key != anagram_key {
            if last_anagram_key.len() != anagram_key.len() {
                num_sets = 1;
            } else {
                num_sets += 1;
            }
            num_in_set = 0;
            last_anagram_key = anagram_key;
        }
        num_in_set += 1;
        csv_out.serialize(((&words[word_at], len, ways), num_sets, num_in_set))?;
    }
    csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
    Ok(())
}

// https://github.com/aappleby/smhasher/blob/0ff96f7835817a27d0487325b6c16033e2992eb5/src/MurmurHash3.cpp#L83-L87
#[inline(always)]
fn wmp3_hash(bit_rack: u128) -> u32 {
    alphagram::mixed(bit_rack) as u32
}

#[inline]
fn do_quackle<R: WgReader>(
    dawg_path: &str,
    out: &str,
    make_reader_fn: impl FnOnce(usize) -> R,
) -> error::Returns<()> {
    let quackle_bytes = &read_to_end(&mut make_reader(dawg_path)?)?;
    if 20 >= quackle_bytes.len() {
        return Err("out of bounds".into());
    }
    let alpha_size = quackle_bytes[20] as usize;
    let mut alpha = Vec::with_capacity(alpha_size);
    let mut p = 21;
    for _ in 0..alpha_size {
        let p0 = p;
        loop {
            if p >= quackle_bytes.len() {
                return Err("out of bounds".into());
            }
            if quackle_bytes[p] == b' ' {
                alpha.push(std::str::from_utf8(&quackle_bytes[p0..p])?);
                p += 1;
                break;
            }
            p += 1;
        }
    }
    let reader = make_reader_fn(p);
    if 1 >= reader.len(quackle_bytes) {
        return Err("out of bounds".into());
    }
    dump_dawg(
        out,
        &QuackleAlphabetLabel { alpha: &alpha },
        &reader,
        quackle_bytes,
        1,
        None,
    )
}

#[inline]
fn do_wmp(
    wmp_path: &str,
    out: &str,
    alphabet: &alphabet::Alphabet,
    words_only: bool,
) -> error::Returns<()> {
    let alphabet_label = &WolgesAlphabetLabel { alphabet };
    let alphabet_label_allow_blank = &WolgesAlphabetLabelAllowBlank { alphabet };

    // wmp: olaugh's wordmap from jvc56/MAGPIE.
    let wmp_bytes = &read_to_end(&mut make_reader(wmp_path)?)?;
    if wmp_bytes.len() < 6 {
        return Err("out of bounds".into());
    }

    let mut ret = String::new();

    let wmp_ver = wmp_bytes[0];
    let wmp_entry_size: usize = if wmp_ver < 3 { 28 } else { 32 };
    let max_len = wmp_bytes[1];
    let mut r = 2;
    let max_word_lookup_results = read_le_u32(wmp_bytes, r);
    r += 4;
    if wmp_bytes.len() < 10 {
        return Err("out of bounds".into());
    }
    let max_blank_pair_results;
    if wmp_ver < 2 {
        max_blank_pair_results = read_le_u32(wmp_bytes, r);
        r += 4;
    } else {
        max_blank_pair_results = 0;
    }
    if !words_only {
        write!(
            ret,
            "wmp {wmp_ver} len 2..{max_len} max_word_lookup_results={max_word_lookup_results}"
        )?;
        if wmp_ver < 2 {
            write!(ret, " max_blank_pair_results={max_blank_pair_results}")?;
        }
        ret.push('\n');
    }
    let mut expected_max_word_lookup_results = 0;
    let mut expected_max_blank_pair_results = 0;
    for len in 2..=max_len {
        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_word_buckets = read_le_u32(wmp_bytes, r);
        if wmp_ver >= 3 && !wmp_bylen_num_word_buckets.is_power_of_two() {
            return Err("unsupported bucket size".into());
        }
        r += 4;
        let wmp_bylen_word_buckets_ofs = r;
        r += 4 * (1 + wmp_bylen_num_word_buckets as usize);
        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_word_entries = read_le_u32(wmp_bytes, r);
        r += 4;
        let wmp_bylen_word_entries_ofs = r;
        r += wmp_entry_size * wmp_bylen_num_word_entries as usize;
        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_words = read_le_u32(wmp_bytes, r);
        r += 4;
        let wmp_bylen_words_ofs = r;
        let wmp_bylen_words_len = len as usize * wmp_bylen_num_words as usize;
        r += wmp_bylen_words_len;

        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_blank_buckets = read_le_u32(wmp_bytes, r);
        if wmp_ver >= 3 && !wmp_bylen_num_blank_buckets.is_power_of_two() {
            return Err("unsupported bucket size".into());
        }
        r += 4;
        let wmp_bylen_blank_buckets_ofs = r;
        r += 4 * (1 + wmp_bylen_num_blank_buckets as usize);
        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_blank_entries = read_le_u32(wmp_bytes, r);
        r += 4;
        let wmp_bylen_blank_entries_ofs = r;
        r += wmp_entry_size * wmp_bylen_num_blank_entries as usize;

        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_double_blank_buckets = read_le_u32(wmp_bytes, r);
        if wmp_ver >= 3 && !wmp_bylen_num_double_blank_buckets.is_power_of_two() {
            return Err("unsupported bucket size".into());
        }
        r += 4;
        let wmp_bylen_double_blank_buckets_ofs = r;
        r += 4 * (1 + wmp_bylen_num_double_blank_buckets as usize);
        if wmp_bytes.len() < r + 4 {
            return Err("out of bounds".into());
        }
        let wmp_bylen_num_double_blank_entries = read_le_u32(wmp_bytes, r);
        r += 4;
        let wmp_bylen_double_blank_entries_ofs = r;
        r += wmp_entry_size * wmp_bylen_num_double_blank_entries as usize;
        let wmp_bylen_blank_pairs_ofs;
        let wmp_bylen_blank_pairs_len;
        if wmp_ver < 2 {
            if wmp_bytes.len() < r + 4 {
                return Err("out of bounds".into());
            }
            let wmp_bylen_num_blank_pairs = read_le_u32(wmp_bytes, r);
            r += 4;
            wmp_bylen_blank_pairs_ofs = r;
            wmp_bylen_blank_pairs_len = 2 * wmp_bylen_num_blank_pairs as usize;
            r += wmp_bylen_blank_pairs_len;
        } else {
            wmp_bylen_blank_pairs_ofs = 0;
            wmp_bylen_blank_pairs_len = 0;
        }

        if wmp_bytes.len() < r {
            return Err("out of bounds".into());
        }
        check_wmp_buckets(
            wmp_bytes,
            wmp_bylen_word_buckets_ofs,
            wmp_bylen_num_word_buckets,
            wmp_bylen_num_word_entries,
        )?;
        check_wmp_buckets(
            wmp_bytes,
            wmp_bylen_blank_buckets_ofs,
            wmp_bylen_num_blank_buckets,
            wmp_bylen_num_blank_entries,
        )?;
        check_wmp_buckets(
            wmp_bytes,
            wmp_bylen_double_blank_buckets_ofs,
            wmp_bylen_num_double_blank_buckets,
            wmp_bylen_num_double_blank_entries,
        )?;
        if words_only {
            // inlined words
            for bucket_idx in 0..wmp_bylen_num_word_buckets {
                let mut p = wmp_bylen_word_buckets_ofs + bucket_idx as usize * 4;
                let bucket_start_idx = read_le_u32(wmp_bytes, p);
                p += 4;
                let bucket_end_idx = read_le_u32(wmp_bytes, p);
                for entry_idx in bucket_start_idx..bucket_end_idx {
                    p = wmp_bylen_word_entries_ofs + entry_idx as usize * wmp_entry_size;
                    let num_elts;
                    if wmp_bytes[p] == 0 {
                        // uninlined words
                        // this is len * index, in bytes.
                        p += 8;
                        let initial_ofs = read_le_u32(wmp_bytes, p);
                        p += 4;
                        num_elts = read_le_u32(wmp_bytes, p);
                        check_wmp_run(initial_ofs, num_elts, len as usize, wmp_bylen_words_len)?;
                        p = wmp_bylen_words_ofs + initial_ofs as usize;
                    } else {
                        // inlined words
                        num_elts = (wmp_bytes[p..p + 16]
                            .iter()
                            .position(|&b| b == 0)
                            .unwrap_or(16)
                            / len as usize) as u32;
                    }
                    for _ in 0..num_elts {
                        for _ in 0..len {
                            alphabet_label.label(&mut ret, wmp_bytes[p])?;
                            p += 1;
                        }
                        ret.push('\n');
                    }
                }
            }
        } else {
            writeln!(ret, "\nlength: {len}")?;

            // if there are n buckets, there are n+1 indexes:
            // [0==s0, e0==s1, e1==s2, ..., en==num_entries].
            writeln!(ret, "\nword buckets: {wmp_bylen_num_word_buckets}")?;
            for bucket_idx in 0..wmp_bylen_num_word_buckets {
                let mut p = wmp_bylen_word_buckets_ofs + bucket_idx as usize * 4;
                let bucket_start_idx = read_le_u32(wmp_bytes, p);
                p += 4;
                let bucket_end_idx = read_le_u32(wmp_bytes, p);
                if bucket_start_idx != bucket_end_idx {
                    writeln!(ret, "bucket {bucket_idx}/{wmp_bylen_num_word_buckets}:")?;
                    for entry_idx in bucket_start_idx..bucket_end_idx {
                        p = wmp_bylen_word_entries_ofs + entry_idx as usize * wmp_entry_size + 16;
                        let bit_rack = wmp_read_bit_rack(
                            wmp_bytes,
                            p,
                            wmp_ver,
                            wmp_bylen_num_word_buckets,
                            bucket_idx,
                        );
                        if wmp_ver >= 3
                            && bucket_idx != wmp3_hash(bit_rack) % wmp_bylen_num_word_buckets
                        {
                            return Err("mishashed entry".into());
                        }
                        write!(ret, "  {bit_rack:032x} ")?;
                        for i in 0..32 {
                            for _ in 0..(bit_rack >> (4 * i)) as usize & 0xf {
                                alphabet_label.label(&mut ret, i)?;
                            }
                        }
                        ret.push_str(" =");
                        p -= 16;
                        let num_elts;
                        if wmp_bytes[p] == 0 {
                            // uninlined words
                            // this is len * index, in bytes.
                            p += 8;
                            let initial_ofs = read_le_u32(wmp_bytes, p);
                            p += 4;
                            num_elts = read_le_u32(wmp_bytes, p);
                            check_wmp_run(
                                initial_ofs,
                                num_elts,
                                len as usize,
                                wmp_bylen_words_len,
                            )?;
                            p = wmp_bylen_words_ofs + initial_ofs as usize;
                        } else {
                            // inlined words
                            num_elts = (wmp_bytes[p..p + 16]
                                .iter()
                                .position(|&b| b == 0)
                                .unwrap_or(16)
                                / len as usize) as u32;
                        }
                        for _ in 0..num_elts {
                            ret.push(' ');
                            for _ in 0..len {
                                alphabet_label.label(&mut ret, wmp_bytes[p])?;
                                p += 1;
                            }
                        }
                        ret.push('\n');
                    }
                }
            }

            writeln!(ret, "\nblank buckets: {wmp_bylen_num_blank_buckets}")?;
            for bucket_idx in 0..wmp_bylen_num_blank_buckets {
                let mut p = wmp_bylen_blank_buckets_ofs + bucket_idx as usize * 4;
                let bucket_start_idx = read_le_u32(wmp_bytes, p);
                p += 4;
                let bucket_end_idx = read_le_u32(wmp_bytes, p);
                if bucket_start_idx != bucket_end_idx {
                    writeln!(ret, "bucket {bucket_idx}/{wmp_bylen_num_blank_buckets}:")?;
                    for entry_idx in bucket_start_idx..bucket_end_idx {
                        p = wmp_bylen_blank_entries_ofs + entry_idx as usize * wmp_entry_size + 8;
                        let bits = read_le_u32(wmp_bytes, p);
                        p += 8;
                        let bit_rack = wmp_read_bit_rack(
                            wmp_bytes,
                            p,
                            wmp_ver,
                            wmp_bylen_num_blank_buckets,
                            bucket_idx,
                        );
                        if wmp_ver >= 3
                            && bucket_idx != wmp3_hash(bit_rack) % wmp_bylen_num_blank_buckets
                        {
                            return Err("mishashed entry".into());
                        }
                        write!(ret, "  {bit_rack:032x} ")?;
                        for i in 0..32 {
                            for _ in 0..(bit_rack >> (4 * i)) as usize & 0xf {
                                alphabet_label_allow_blank.label(&mut ret, i)?;
                            }
                        }
                        ret.push_str(" = ");
                        for i in 0..32 {
                            if bits & (1 << i) != 0 {
                                alphabet_label.label(&mut ret, i)?;
                            }
                        }
                        ret.push('\n');
                    }
                }
            }

            writeln!(
                ret,
                "\ndouble blank buckets: {wmp_bylen_num_double_blank_buckets}"
            )?;
            // else the lookups below divide by 0
            if wmp_bylen_num_double_blank_entries != 0
                && (wmp_bylen_num_word_buckets == 0
                    || (wmp_ver >= 2 && wmp_bylen_num_blank_buckets == 0))
            {
                return Err("invalid double blank entry".into());
            }
            if wmp_ver < 2 {
                for bucket_idx in 0..wmp_bylen_num_double_blank_buckets {
                    let mut p = wmp_bylen_double_blank_buckets_ofs + bucket_idx as usize * 4;
                    let bucket_start_idx = read_le_u32(wmp_bytes, p);
                    p += 4;
                    let bucket_end_idx = read_le_u32(wmp_bytes, p);
                    if bucket_start_idx != bucket_end_idx {
                        writeln!(
                            ret,
                            "bucket {bucket_idx}/{wmp_bylen_num_double_blank_buckets}:"
                        )?;
                        for entry_idx in bucket_start_idx..bucket_end_idx {
                            p = wmp_bylen_double_blank_entries_ofs
                                + entry_idx as usize * wmp_entry_size
                                + 16;
                            let quotient = read_le_u96(wmp_bytes, p);
                            let bit_rack = quotient
                                * u128::from(wmp_bylen_num_double_blank_buckets)
                                + u128::from(bucket_idx);
                            write!(ret, "  {bit_rack:032x} ")?;
                            for i in 0..32 {
                                for _ in 0..(bit_rack >> (4 * i)) as usize & 0xf {
                                    alphabet_label_allow_blank.label(&mut ret, i)?;
                                }
                            }
                            ret.push_str(" =");
                            let mut this_word_lookup_results = 0u32;
                            p -= 16;
                            let num_elts;
                            if wmp_bytes[p] == 0 {
                                p += 8;
                                let initial_ofs = read_le_u32(wmp_bytes, p);
                                p += 4;
                                num_elts = read_le_u32(wmp_bytes, p);
                                check_wmp_run(initial_ofs, num_elts, 2, wmp_bylen_blank_pairs_len)?;
                                p = wmp_bylen_blank_pairs_ofs + initial_ofs as usize;
                            } else {
                                num_elts = (wmp_bytes[p..p + 16]
                                    .iter()
                                    .position(|&b| b == 0)
                                    .unwrap_or(16)
                                    >> 1) as u32;
                            }
                            for _ in 0..num_elts {
                                ret.push(' ');
                                let mut unblanked_bit_rack = bit_rack & !0xf;
                                for _ in 0..2 {
                                    let tile = wmp_bytes[p];
                                    // 32 tiles, four bits each
                                    if tile >= 32 {
                                        return Err("invalid tile".into());
                                    }
                                    unblanked_bit_rack =
                                        unblanked_bit_rack.wrapping_add(1 << (4 * tile));
                                    alphabet_label.label(&mut ret, tile)?;
                                    p += 1;
                                }

                                {
                                    // shadow all the variables inside here.
                                    let mut sought_quotient =
                                        unblanked_bit_rack / u128::from(wmp_bylen_num_word_buckets);
                                    let bucket_idx = (unblanked_bit_rack
                                        % u128::from(wmp_bylen_num_word_buckets))
                                        as u32;
                                    // write something if ZA/ZE/ZO overflow.
                                    if sought_quotient >> 96 != 0 {
                                        sought_quotient &= (1u128 << 96) - 1;
                                        write!(
                                            ret,
                                            " _OVERFLOW(0x{unblanked_bit_rack:032x}.divmod({wmp_bylen_num_word_buckets})=[0x{sought_quotient:024x},{bucket_idx}])"
                                        )?;
                                    }
                                    let mut p =
                                        wmp_bylen_word_buckets_ofs + bucket_idx as usize * 4;
                                    let bucket_start_idx = read_le_u32(wmp_bytes, p);
                                    p += 4;
                                    let bucket_end_idx = read_le_u32(wmp_bytes, p);
                                    let mut found = false;
                                    for entry_idx in bucket_start_idx..bucket_end_idx {
                                        p = wmp_bylen_word_entries_ofs
                                            + entry_idx as usize * wmp_entry_size
                                            + 16;
                                        let quotient = read_le_u96(wmp_bytes, p);
                                        if quotient == sought_quotient {
                                            p -= 16;
                                            let num_elts = if wmp_bytes[p] == 0 {
                                                p += 12;
                                                read_le_u32(wmp_bytes, p)
                                            } else {
                                                (wmp_bytes[p..p + 16]
                                                    .iter()
                                                    .position(|&b| b == 0)
                                                    .unwrap_or(16)
                                                    / len as usize)
                                                    as u32
                                            };
                                            this_word_lookup_results =
                                                this_word_lookup_results.saturating_add(num_elts);
                                            found = true;
                                            break;
                                        }
                                    }
                                    if !found {
                                        return Err("invalid double blank entry".into());
                                    }
                                }
                            }
                            expected_max_word_lookup_results = expected_max_word_lookup_results
                                .max(u32::from(len).saturating_mul(this_word_lookup_results));
                            expected_max_blank_pair_results =
                                expected_max_blank_pair_results.max(num_elts.saturating_mul(2));
                            ret.push('\n');
                        }
                    }
                }
            } else {
                for bucket_idx in 0..wmp_bylen_num_double_blank_buckets {
                    let mut p = wmp_bylen_double_blank_buckets_ofs + bucket_idx as usize * 4;
                    let bucket_start_idx = read_le_u32(wmp_bytes, p);
                    p += 4;
                    let bucket_end_idx = read_le_u32(wmp_bytes, p);
                    if bucket_start_idx != bucket_end_idx {
                        writeln!(
                            ret,
                            "bucket {bucket_idx}/{wmp_bylen_num_double_blank_buckets}:"
                        )?;
                        for entry_idx in bucket_start_idx..bucket_end_idx {
                            p = wmp_bylen_double_blank_entries_ofs
                                + entry_idx as usize * wmp_entry_size
                                + 8;
                            let bits = read_le_u32(wmp_bytes, p);
                            p += 8;
                            let bit_rack = wmp_read_bit_rack(
                                wmp_bytes,
                                p,
                                wmp_ver,
                                wmp_bylen_num_double_blank_buckets,
                                bucket_idx,
                            );
                            if wmp_ver >= 3
                                && bucket_idx
                                    != wmp3_hash(bit_rack) % wmp_bylen_num_double_blank_buckets
                            {
                                return Err("mishashed entry".into());
                            }
                            write!(ret, "  {bit_rack:032x} ")?;
                            for i in 0..32 {
                                for _ in 0..(bit_rack >> (4 * i)) as usize & 0xf {
                                    alphabet_label_allow_blank.label(&mut ret, i)?;
                                }
                            }
                            ret.push_str(" =");
                            let mut this_word_lookup_results = 0u32;
                            for first_i in 0..32 {
                                if bits & (1 << first_i) != 0 {
                                    // a corrupt bit rack wraps
                                    let b1_bit_rack =
                                        bit_rack.wrapping_sub(1).wrapping_add(1 << (4 * first_i));
                                    {
                                        // shadow all the variables inside here.
                                        let mut sought_quotient = 0;
                                        let bucket_idx;
                                        if wmp_ver < 3 {
                                            sought_quotient = b1_bit_rack
                                                / u128::from(wmp_bylen_num_blank_buckets);
                                            bucket_idx = (b1_bit_rack
                                                % u128::from(wmp_bylen_num_blank_buckets))
                                                as u32;
                                            // write something if ZA/ZE/ZO overflow.
                                            if sought_quotient >> 96 != 0 {
                                                sought_quotient &= (1u128 << 96) - 1;
                                                write!(
                                                    ret,
                                                    " _OVERFLOW(0x{b1_bit_rack:032x}.divmod({wmp_bylen_num_blank_buckets})=[0x{sought_quotient:024x},{bucket_idx}])"
                                                )?;
                                            }
                                        } else {
                                            bucket_idx = wmp3_hash(b1_bit_rack)
                                                % wmp_bylen_num_blank_buckets;
                                        }
                                        let mut p =
                                            wmp_bylen_blank_buckets_ofs + bucket_idx as usize * 4;
                                        let bucket_start_idx = read_le_u32(wmp_bytes, p);
                                        p += 4;
                                        let bucket_end_idx = read_le_u32(wmp_bytes, p);
                                        let mut found = false;
                                        for entry_idx in bucket_start_idx..bucket_end_idx {
                                            p = wmp_bylen_blank_entries_ofs
                                                + entry_idx as usize * wmp_entry_size
                                                + 16;
                                            let key_check = if wmp_ver < 3 {
                                                let quotient = read_le_u96(wmp_bytes, p);
                                                quotient == sought_quotient
                                            } else {
                                                let this_bit_rack = read_le_u128_full(wmp_bytes, p);
                                                this_bit_rack == b1_bit_rack
                                            };
                                            if key_check {
                                                p -= 8;
                                                let b1_bits = read_le_u32(wmp_bytes, p);
                                                {
                                                    for i in first_i..32 {
                                                        if b1_bits & (1 << i) != 0 {
                                                            ret.push(' ');
                                                            alphabet_label
                                                                .label(&mut ret, first_i)?;
                                                            alphabet_label.label(&mut ret, i)?;

                                                            let unblanked_bit_rack = (b1_bit_rack
                                                                & !0xf)
                                                                .wrapping_add(1 << (4 * i));
                                                            {
                                                                // shadow all the variables inside here.
                                                                let mut sought_quotient = 0;
                                                                let bucket_idx;
                                                                if wmp_ver < 3 {
                                                                    sought_quotient =
                                                                    unblanked_bit_rack
                                                                        / u128::from(wmp_bylen_num_word_buckets);
                                                                    bucket_idx = (unblanked_bit_rack
                                                                        % u128::from(wmp_bylen_num_word_buckets))
                                                                        as u32;
                                                                    // write something if ZA/ZE/ZO overflow.
                                                                    if sought_quotient >> 96 != 0 {
                                                                        sought_quotient &=
                                                                            (1u128 << 96) - 1;
                                                                        write!(
                                                                            ret,
                                                                            " _OVERFLOW(0x{unblanked_bit_rack:032x}.divmod({wmp_bylen_num_word_buckets})=[0x{sought_quotient:024x},{bucket_idx}])"
                                                                        )?;
                                                                    }
                                                                } else {
                                                                    bucket_idx = wmp3_hash(unblanked_bit_rack) % wmp_bylen_num_word_buckets;
                                                                }
                                                                let mut p =
                                                                    wmp_bylen_word_buckets_ofs
                                                                        + bucket_idx as usize * 4;
                                                                let bucket_start_idx =
                                                                    read_le_u32(wmp_bytes, p);
                                                                p += 4;
                                                                let bucket_end_idx =
                                                                    read_le_u32(wmp_bytes, p);
                                                                let mut found = false;
                                                                for entry_idx in
                                                                    bucket_start_idx..bucket_end_idx
                                                                {
                                                                    p = wmp_bylen_word_entries_ofs
                                                                        + entry_idx as usize
                                                                            * wmp_entry_size
                                                                        + 16;
                                                                    let key_check = if wmp_ver < 3 {
                                                                        let quotient = read_le_u96(
                                                                            wmp_bytes, p,
                                                                        );
                                                                        quotient == sought_quotient
                                                                    } else {
                                                                        let this_bit_rack =
                                                                            read_le_u128_full(
                                                                                wmp_bytes, p,
                                                                            );
                                                                        this_bit_rack
                                                                            == unblanked_bit_rack
                                                                    };
                                                                    if key_check {
                                                                        p -= 16;
                                                                        let num_elts =
                                                                            if wmp_bytes[p] == 0 {
                                                                                p += 12;
                                                                                read_le_u32(
                                                                                    wmp_bytes, p,
                                                                                )
                                                                            } else {
                                                                                (wmp_bytes
                                                                                    [p..p + 16]
                                                                                    .iter()
                                                                                    .position(
                                                                                        |&b| b == 0,
                                                                                    )
                                                                                    .unwrap_or(16)
                                                                                    / len as usize)
                                                                                    as u32
                                                                            };
                                                                        this_word_lookup_results =
                                                                                        this_word_lookup_results
                                                                                            .saturating_add(num_elts);
                                                                        found = true;
                                                                        break;
                                                                    }
                                                                }
                                                                if !found {
                                                                    return Err("invalid double blank entry".into());
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                found = true;
                                                break;
                                            }
                                        }
                                        if !found {
                                            return Err("invalid double blank entry".into());
                                        }
                                    }
                                }
                            }
                            expected_max_word_lookup_results = expected_max_word_lookup_results
                                .max(u32::from(len).saturating_mul(this_word_lookup_results));
                            ret.push('\n');
                        }
                    }
                }
            }
        }
    }

    if !words_only {
        ret.push('\n');
        if expected_max_blank_pair_results != max_blank_pair_results {
            writeln!(
                ret,
                "max_blank_pair_results != {max_blank_pair_results} (expected {expected_max_blank_pair_results})"
            )?;
        }
        if expected_max_word_lookup_results != max_word_lookup_results {
            writeln!(
                ret,
                "max_word_lookup_results != {max_word_lookup_results} (expected {expected_max_word_lookup_results})"
            )?;
        }
    }

    if wmp_bytes.len() != r {
        return Err("incorrect file size".into());
    }

    write_out(out, ret.as_bytes())?;
    Ok(())
}

#[inline]
fn do_task<AlphabetMaker: FnOnce() -> error::Returns<alphabet::Alphabet>>(
    task: Task,
    make_alphabet: AlphabetMaker,
) -> error::Returns<()> {
    match task {
        Task::Hash { input } => {
            let bytes = read_to_end(&mut make_reader(&input)?)?;
            // an answer printed, as prob and kwg-check print theirs
            writeln!(
                std::io::stdout(),
                "{input:?}[{} bytes {:016x}]",
                bytes.len(),
                wolges::digest::Digest::of(&bytes)
            )?;
            Ok(())
        }
        Task::Klv { klv, leaves, out } => {
            // klv16: same as klv1, but scales by 8.0 instead of 256.0.
            // for use with olaugh/magpie-retro.
            let is_klv16 = klv.is_some();
            let alphabet = make_alphabet()?;
            let reader = &KbwgReader {};
            let klv_bytes = &check_klv(&read_to_end(&mut make_reader(&leaves)?)?, Some(&alphabet))?;
            let parts = parse_klv(klv_bytes)?;
            let kwg_bytes = parts.kwg_bytes;
            let mut r = parts.r;
            let is_klv2 = !is_klv16 && parts.is_klv2;
            if r + parts.lv_len * if is_klv2 { 4 } else { 2 } != klv_bytes.len() {
                return Err("incorrect number of leave values".into());
            }
            let scale = if is_klv16 { 1.0 / 8.0 } else { 1.0 / 256.0 };
            let mut csv_out = csv::Writer::from_writer(make_writer(&out)?);
            let mut value_text = String::new();
            iter_dawg(
                DawgSource {
                    a: &WolgesAlphabetLabel {
                        alphabet: &alphabet,
                    },
                    r: reader,
                    b: kwg_bytes,
                    initial_idx: reader.arc_index(kwg_bytes, 0),
                    blank_str: alphabet.of_rack(0),
                },
                &mut |s: &str| {
                    let v = if is_klv2 && klv_bytes.len() >= r + 4 {
                        let v = f32::from_bits(read_le_u32(klv_bytes, r));
                        r += 4;
                        v
                    } else if !is_klv2 && klv_bytes.len() >= r + 2 {
                        r += 2;
                        f32::from(read_le_u16(klv_bytes, r - 2) as i16) * scale
                    } else {
                        return Err("missing leaves".into());
                    };
                    klv::value_text_into(v, &mut value_text);
                    csv_out.serialize((s, &value_text))?;
                    Ok(())
                },
                &mut default_in,
                &mut default_out,
            )?;
            if r != klv_bytes.len() {
                return Err("too many leaves".into());
            }
            csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::Krt { krt, out } => {
            let alphabet = make_alphabet()?;
            let mut out = std::io::BufWriter::new(make_writer(&out)?);
            do_krt(&read_to_end(&mut make_reader(&krt)?)?, &alphabet, &mut out)?;
            out.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::Kwg {
            graph_file,
            out,
            graph,
            blanks,
        } => {
            if blanks && matches!(graph, Graph::Gaddag) {
                return Err("--blanks reads a dawg: tile 0 is the gaddag's separator".into());
            }
            let alphabet = make_alphabet()?;
            let (initial_node_idx, blank_str) = match (graph, blanks) {
                (Graph::Dawg, false) => (0, None),
                (Graph::Dawg, true) => (0, alphabet.of_rack(0)),
                (Graph::Gaddag, _) => (1, Some("@")),
            };
            do_wg_dawg(
                &graph_file.load(Some(&alphabet))?,
                &out,
                &alphabet,
                initial_node_idx,
                blank_str,
            )
        }
        Task::KwgNodes {
            graph_file,
            out,
            blanks,
        } => {
            let alphabet = make_alphabet()?;
            let blank_str = if blanks { alphabet.of_rack(0) } else { None };
            do_wg_nodes(
                &graph_file.load(Some(&alphabet))?,
                &out,
                &alphabet,
                blank_str,
            )
        }
        Task::KwgProb { graph_file, out } => {
            let alphabet = make_alphabet()?;
            do_wg_prob(&graph_file.load(Some(&alphabet))?, &out, &alphabet)
        }
        Task::Prob { words } => {
            let alphabet = make_alphabet()?;
            let alphabet_reader = &alphabet::AlphabetReader::new_for_words(&alphabet);
            let mut word_prob = prob::WordProbability::new(&alphabet);
            let mut v = Vec::new();
            for word in &words {
                v.clear();
                let sb = &word.as_bytes();
                let mut ix = 0;
                while ix < sb.len() {
                    if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                        v.push(tile);
                        ix = end_ix;
                    } else {
                        return Err("invalid tile".into());
                    }
                }
                writeln!(std::io::stdout(), "{}", word_prob.word_draw_ways(&v))?;
            }
            Ok(())
        }
        Task::KlvAnagramSub { leaves, out, rack } => {
            do_klv_anagram(&leaves, &out, &rack, &make_alphabet()?, AnagramMode::Sub)
        }
        Task::KlvAnagram { leaves, out, rack } => {
            do_klv_anagram(&leaves, &out, &rack, &make_alphabet()?, AnagramMode::Exact)
        }
        Task::KlvAnagramSuper { leaves, out, rack } => {
            do_klv_anagram(&leaves, &out, &rack, &make_alphabet()?, AnagramMode::Super)
        }
        Task::KwgAnagramSub {
            graph_file,
            out,
            rack,
        } => wg_anagram(
            &graph_file,
            &out,
            &rack,
            &make_alphabet()?,
            AnagramMode::Sub,
        ),
        Task::KwgAnagram {
            graph_file,
            out,
            rack,
        } => wg_anagram(
            &graph_file,
            &out,
            &rack,
            &make_alphabet()?,
            AnagramMode::Exact,
        ),
        Task::KwgAnagramSuper {
            graph_file,
            out,
            rack,
        } => wg_anagram(
            &graph_file,
            &out,
            &rack,
            &make_alphabet()?,
            AnagramMode::Super,
        ),
        Task::WoadwageAnagram {
            graph_file,
            out,
            rack,
            jumbled,
        } => {
            let alphabet = make_alphabet()?;
            let graph = graph_file.load_for_woadwage(&alphabet, jumbled)?;
            let reader = alphabet::AlphabetReader::new_for_racks(&alphabet);
            let mut tiles = Vec::new();
            reader.set_word(&rack, &mut tiles)?;
            let mut writer = std::io::BufWriter::new(make_writer(&out)?);
            if jumbled {
                for (spelling, first_len) in woadwage::jumbled_anagrams(&graph, &tiles) {
                    write_joined(&mut writer, &alphabet, &spelling, first_len)?;
                    writeln!(writer)?;
                }
            } else {
                for spelling in woadwage::anagrams(&graph, &tiles) {
                    for tile in spelling {
                        writer
                            .write_all(alphabet.of_board(tile).ok_or("invalid tile")?.as_bytes())?;
                    }
                    writeln!(writer)?;
                }
            }
            writer.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::WoadwageCheck {
            graph_file,
            words,
            jumbled,
        } => {
            let alphabet = make_alphabet()?;
            let graph = graph_file.load_for_woadwage(&alphabet, jumbled)?;
            let reader = alphabet::AlphabetReader::new_for_words(&alphabet);
            let words = (words.iter())
                .map(|word| {
                    let mut tiles = Vec::new();
                    reader.set_word(word, &mut tiles)?;
                    Ok(tiles)
                })
                .collect::<error::Returns<Vec<_>>>()?;
            // a line a word: the word, a colon, then each of its partitionings
            let mut writer = std::io::BufWriter::new(std::io::stdout());
            let mut accepted = true;
            for tiles in &words {
                let partitionings = if jumbled {
                    woadwage::jumbled_partitionings(&graph, tiles)
                } else {
                    woadwage::partitionings(&graph, tiles)
                };
                accepted &= !partitionings.is_empty();
                write_joined(&mut writer, &alphabet, tiles, tiles.len())?;
                writer.write_all(b":")?;
                for first_len in partitionings {
                    writer.write_all(b" ")?;
                    write_joined(&mut writer, &alphabet, tiles, first_len)?;
                }
                writeln!(writer)?;
            }
            writer.flush()?;
            writeln!(
                std::io::stdout(),
                "{}",
                if accepted {
                    "Play is Acceptable"
                } else {
                    "Play is NOT acceptable"
                }
            )?;
            Ok(())
        }
        Task::KwgCheck { graph_file, words } => {
            let alphabet = make_alphabet()?;
            do_wg_check(&graph_file.load(Some(&alphabet))?, &words, &alphabet)
        }
        Task::Q2Ort { ort, out } => {
            let alphabet = make_alphabet()?;
            // ort: olaugh rack table.
            // the format was discussed in woogles discord.
            // https://discord.com/channels/741321677828522035/1157118170398724176/1164983643836530759
            let ort_bytes = &read_to_end(&mut make_reader(&ort)?)?;
            if ort_bytes.len() < 8 {
                return Err("out of bounds".into());
            }
            let mut r = 0;
            let ort_num_buckets = read_le_u32(ort_bytes, r);
            r += 4;
            let ort_num_values = read_le_u32(ort_bytes, r);
            r += 4;
            // both counts come from the file: in 64 bits, no pair of them can
            // wrap the size
            if (ort_bytes.len() as u64)
                < r as u64 + (u64::from(ort_num_buckets) + 1 + u64::from(ort_num_values)) * 4
            {
                return Err("out of bounds".into());
            }
            let mut ort_buckets = Vec::with_capacity(ort_num_buckets as usize + 1);
            for _ in 0..=ort_num_buckets {
                ort_buckets.push(read_le_u32(ort_bytes, r));
                r += 4;
            }
            let mut ort_values = Vec::with_capacity(ort_num_values as usize);
            for _ in 0..ort_num_values {
                ort_values.push(read_le_u32(ort_bytes, r));
                r += 4;
            }
            if r != ort_bytes.len() {
                return Err("too many bytes".into());
            }
            if ort_buckets[0] != 0
                || ort_buckets[ort_num_buckets as usize] != ort_num_values
                || ort_buckets.windows(2).any(|x| x[0] > x[1])
            {
                return Err("invalid buckets".into());
            }
            let mut csv_out = csv::Writer::from_writer(make_writer(&out)?);
            let mut rack_str = String::new();
            for bucket_num in 0..ort_num_buckets {
                let mut next_allowed_quotient = 0;
                for value in &ort_values[ort_buckets[bucket_num as usize] as usize
                    ..ort_buckets[bucket_num as usize + 1] as usize]
                {
                    let quotient = value & 0x3fff; // 14 bits
                    if quotient < next_allowed_quotient {
                        return Err("quotients not sorted/unique".into());
                    }
                    next_allowed_quotient = quotient + 1;
                    // bucket_num is remainder, i.e. orig_hash % ort_num_buckets == bucket_num.
                    let orig_hash =
                        u64::from(quotient) * u64::from(ort_num_buckets) + u64::from(bucket_num);
                    rack_str.clear();
                    // recover rack_str from orig_hash, each tile uses 5 bits but can be shorter than 7 elements.
                    let mut last_seen_tile = 0;
                    if (orig_hash >> 35) != 0 {
                        return Err("too many tiles".into());
                    }
                    for shift in &[30, 25, 20, 15, 10, 5, 0] {
                        let tile = ((orig_hash >> shift) & 0x1f) as u8;
                        if tile < last_seen_tile {
                            return Err("tiles not sorted".into());
                        }
                        last_seen_tile = tile;
                        if tile != 0 {
                            rack_str.push_str(
                                alphabet
                                    .of_rack(if tile == alphabet.len() { 0 } else { tile })
                                    .ok_or("invalid tile")?,
                            );
                        }
                    }
                    // last 6 numbers are f(0)..f(5) where f(b) = max r (0..7) such
                    // that there exists a word of length b+r with r tiles from
                    // rack and b additional tiles on board.
                    csv_out.serialize((
                        &rack_str,
                        (value >> 14) & 7,
                        (value >> 17) & 7,
                        (value >> 20) & 7,
                        (value >> 23) & 7,
                        (value >> 26) & 7,
                        (value >> 29) & 7,
                    ))?;
                }
            }
            csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::MakeQ2Ort {
            csv,
            out,
            num_buckets,
        } => {
            let num_buckets = num_buckets.get();
            // assume input is good (e.g. no duplicates)
            let alphabet = make_alphabet()?;
            let alphabet_reader = &alphabet::AlphabetReader::new_for_racks(&alphabet);
            let mut csv_reader = csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&csv)?);
            let mut values = Vec::new();
            let mut v = Vec::new();
            // each line read into the one record
            let mut record = csv::StringRecord::new();
            while csv_reader.read_record(&mut record)? {
                if record.len() < 7 {
                    return Err("a line has fewer than 7 fields".into());
                }
                let sb = record[0].as_bytes();
                v.clear();
                let mut ix = 0;
                while ix < sb.len() {
                    if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                        v.push(tile);
                        ix = end_ix;
                    } else {
                        return Err("invalid tile".into());
                    }
                }
                let val = (u32::from(u8::from_str(&record[6])?) << 29)
                    | (u32::from(u8::from_str(&record[5])?) << 26)
                    | (u32::from(u8::from_str(&record[4])?) << 23)
                    | (u32::from(u8::from_str(&record[3])?) << 20)
                    | (u32::from(u8::from_str(&record[2])?) << 17)
                    | (u32::from(u8::from_str(&record[1])?) << 14);
                let mut orig_hash = 0u64;
                v.sort_unstable();
                for &i in &v {
                    if i != 0 {
                        orig_hash <<= 5;
                        orig_hash |= u64::from(i);
                    }
                }
                for &i in &v {
                    if i == 0 {
                        orig_hash <<= 5;
                        orig_hash |= u64::from(alphabet.len());
                    }
                }
                let quotient = orig_hash / u64::from(num_buckets);
                if quotient > 0x3fff {
                    return Err("quotient does not fit in 14 bits".into());
                }
                let bucket_num = (orig_hash % u64::from(num_buckets)) as u32;
                values.push((bucket_num, u32::try_from(quotient)?, val));
            }
            values.sort_unstable();
            let num_values = u32::try_from(values.len())?;
            let mut ret = Vec::with_capacity(4 * (3 + num_buckets as usize + num_values as usize));
            ret.extend(&num_buckets.to_le_bytes());
            ret.extend(&num_values.to_le_bytes());
            let mut bucket_start = 0u32;
            ret.extend(&bucket_start.to_le_bytes());
            let mut max_bucket_size = 0u32;
            for bucket_num in 0..num_buckets {
                let this_bucket_start = bucket_start;
                while bucket_start < num_values && values[bucket_start as usize].0 <= bucket_num {
                    bucket_start += 1
                }
                ret.extend(&bucket_start.to_le_bytes());
                max_bucket_size = max_bucket_size.max(bucket_start - this_bucket_start);
            }
            if bucket_start != num_values {
                return Err("something wrong".into());
            }
            for (_, quotient, val) in values {
                ret.extend(&(quotient | val).to_le_bytes());
            }
            // binary output
            write_out(&out, &ret)?;
            writeln!(
                boxed_stdout_or_stderr(),
                "each bucket has at most {max_bucket_size} values"
            )?;
            Ok(())
        }
        Task::Wmp { wmp, out } => do_wmp(&wmp, &out, &make_alphabet()?, false),
        Task::WmpWords { wmp, out } => do_wmp(&wmp, &out, &make_alphabet()?, true),
        Task::MakeWmp {
            word_list,
            out,
            wmp,
            overflow: allow_overflow,
        } => {
            let is_v1 = matches!(wmp, WmpVersion::One);
            let is_v2 = matches!(wmp, WmpVersion::Two);
            let is_v3_plus = !is_v1 && !is_v2;
            let allow_overflow = allow_overflow && !is_v3_plus;
            let never_inline_b2 = allow_overflow;
            let alphabet = make_alphabet()?;
            let alphabet_reader = &alphabet::AlphabetReader::new_for_words(&alphabet);
            let all_words = read_machine_words_sorted_by_length(
                alphabet_reader,
                &read_to_string(&mut make_reader(&word_list)?)?,
            )?;
            use_writer(&out); // redirect boxed_stdout_or_stderr() if appropriate.
            let mut ret = Vec::<u8>::new();
            let write_u32 = |ret: &mut Vec<u8>, x: u32| {
                ret.extend(&x.to_le_bytes());
            };
            ret.push(if is_v1 {
                1
            } else if is_v2 {
                2
            } else {
                3
            }); // version
            let min_word_len = 2;
            let mut max_word_len = u8::try_from(all_words.last().map_or(0, |x| x.len()))?;
            if allow_overflow {
                max_word_len = max_word_len.max(15);
            }
            let min_num_buckets = if allow_overflow {
                let biggest = std::iter::repeat_n(
                    alphabet.len().saturating_sub(1),
                    alphabet.freq(0) as usize,
                )
                .chain(
                    (1..alphabet.len().min(32))
                        .rev()
                        .flat_map(|tile| std::iter::repeat_n(tile, alphabet.freq(tile) as usize)),
                )
                .take(max_word_len as usize)
                .fold(0u128, |acc, tile| {
                    if (acc >> (tile << 2)) & 0xf < 0xf {
                        acc + (1u128 << (tile << 2))
                    } else {
                        acc
                    }
                });
                let target = 1u128 << 96;
                let lower = u32::try_from(biggest / target)?;
                next_prime(lower.checked_add(1).ok_or("too many word map buckets")?)?
            } else {
                0 // not used
            };
            ret.push(max_word_len);
            write_u32(&mut ret, 0); // placeholder for max_word_lookup_results
            if is_v1 {
                write_u32(&mut ret, 0); // placeholder for max_blank_pair_results
            }
            let mut max_word_lookup_results = 0u32;
            let mut max_blank_pair_results = 0u32;
            // skip over any 1-letter words
            let mut min_idx = all_words.iter().position(|x| x.len() >= 2).unwrap_or(0);
            for this_len in min_word_len..=max_word_len {
                // not using .chunk_by to allow non-consecutive word lengths.
                let max_idx = min_idx + {
                    let this_len = this_len as usize;
                    all_words[min_idx..]
                        .iter()
                        .position(|x| x.len() != this_len)
                        .unwrap_or_else(|| all_words[min_idx..].len())
                };
                let words = &all_words[min_idx..max_idx];
                min_idx = max_idx;

                let mut bits = [0u8; 16];

                let mut b0_vec = Vec::<([u8; 16], bites::Bites)>::with_capacity(words.len());
                for this_word in words {
                    bits.iter_mut().for_each(|m| *m = 0);
                    for &t in this_word.iter() {
                        if t < 32 {
                            let bit_idx = (t >> 1) as usize;
                            if t & 1 == 0 {
                                if bits[bit_idx] & 0xf == 0xf {
                                    return Err(format!(
                                        "word {this_word:?} has too many tile {t}"
                                    )
                                    .into());
                                }
                                bits[bit_idx] += 1;
                            } else {
                                if bits[bit_idx] & 0xf0 == 0xf0 {
                                    return Err(format!(
                                        "word {this_word:?} has too many tile {t}"
                                    )
                                    .into());
                                }
                                bits[bit_idx] += 0x10;
                            }
                        } else {
                            return Err(format!("word {this_word:?} has tile {t}").into());
                        }
                    }
                    b0_vec.push((bits, this_word.clone()));
                }
                b0_vec.sort_unstable();

                // value: (start, end) of same-alphagram words.
                let mut b0_bits = fash::MyHashMap::<[u8; 16], (u32, u32)>::default();
                for (i, (bits, _)) in (1..).zip(b0_vec.iter()) {
                    b0_bits
                        .entry(*bits)
                        .and_modify(|e| e.1 = i)
                        .or_insert_with(|| (i - 1, i));
                }

                // value: bits 1-31 = if adding that tile forms b0_bits.
                // bit 0 should always be 0.
                let mut b1_bits = fash::MyHashMap::<[u8; 16], u32>::default();
                for key_bits in b0_bits.keys() {
                    bits.clone_from(key_bits);
                    bits[0] += 1;
                    for t2 in 0..16 {
                        let b = bits[t2] & if t2 == 0 { 0xf0 } else { 0xff };
                        if b != 0 {
                            let mut v = 1 << (t2 * 2);
                            if b & 0xf != 0 {
                                bits[t2] -= 1;
                                b1_bits.entry(bits).and_modify(|e| *e |= v).or_insert(v);
                                bits[t2] += 1;
                            }
                            if b & 0xf0 != 0 {
                                v <<= 1;
                                bits[t2] -= 0x10;
                                b1_bits.entry(bits).and_modify(|e| *e |= v).or_insert(v);
                                bits[t2] += 0x10;
                            }
                        }
                    }
                    bits[0] -= 1;
                }

                // value: bits 1-31 = if adding that tile forms b1_bits.
                // bit 0 should always be 0.
                let mut b2_bits = fash::MyHashMap::<[u8; 16], u32>::default();
                for (key_bits, val_bits) in b1_bits.iter() {
                    bits.clone_from(key_bits);
                    bits[0] += 1;
                    for t2 in 0..16 {
                        let b = bits[t2] & if t2 == 0 { 0xf0 } else { 0xff };
                        if b != 0 {
                            let mut v = 1 << (t2 * 2);
                            if b & 0xf != 0 && val_bits & !(v - 1) != 0 {
                                bits[t2] -= 1;
                                b2_bits.entry(bits).and_modify(|e| *e |= v).or_insert(v);
                                bits[t2] += 1;
                            }
                            if b & 0xf0 != 0 {
                                v <<= 1;
                                if val_bits & !(v - 1) != 0 {
                                    bits[t2] -= 0x10;
                                    b2_bits.entry(bits).and_modify(|e| *e |= v).or_insert(v);
                                    bits[t2] += 0x10;
                                }
                            }
                        }
                    }
                    bits[0] -= 1;
                }

                let word_count = u32::try_from(b0_bits.len())?;
                let blank_count = u32::try_from(b1_bits.len())?;
                let double_blank_count = u32::try_from(b2_bits.len())?;
                let (num_word_buckets, num_blank_buckets, num_double_blank_buckets) = if is_v3_plus
                {
                    (
                        word_count
                            .checked_next_power_of_two()
                            .ok_or("too many word map buckets")?,
                        blank_count
                            .checked_next_power_of_two()
                            .ok_or("too many word map buckets")?,
                        double_blank_count
                            .checked_next_power_of_two()
                            .ok_or("too many word map buckets")?,
                    )
                } else if allow_overflow {
                    // numbers of buckets in v1/v2.
                    // these are still not correct and will cause overflow.
                    // they are based on top 15 available non-letters
                    // (??ZYYXWW... with the ?s being valued as Z)
                    // even if there is a word like PIZZAZZ.
                    (
                        next_prime(word_count)?.max(min_num_buckets),
                        next_prime(blank_count)?.max(min_num_buckets),
                        next_prime(double_blank_count)?.max(min_num_buckets),
                    )
                } else {
                    let adjust_num_word_buckets =
                        |len: u32, biggest: u128| -> error::Returns<u32> {
                            let guess = next_prime(len)?;
                            let target = 1u128 << 96;
                            if biggest / u128::from(guess) < target {
                                // intentional floor division.
                                Ok(guess)
                            } else {
                                // intentional floor division.
                                // this can still overflow if given 15 of everything!
                                let lower = u32::try_from(biggest / target)?;
                                next_prime(lower.checked_add(1).ok_or("too many word map buckets")?)
                            }
                        };
                    (
                        adjust_num_word_buckets(
                            word_count,
                            b0_bits
                                .keys()
                                .fold(0u128, |acc, bits| acc.max(u128::from_le_bytes(*bits))),
                        )?,
                        adjust_num_word_buckets(
                            blank_count,
                            b1_bits
                                .keys()
                                .fold(0u128, |acc, bits| acc.max(u128::from_le_bytes(*bits))),
                        )?,
                        adjust_num_word_buckets(
                            double_blank_count,
                            b2_bits
                                .keys()
                                .fold(0u128, |acc, bits| acc.max(u128::from_le_bytes(*bits))),
                        )?,
                    )
                };

                // 0-blank section
                {
                    let mut written = Ok(());
                    let mut linearized_buckets = b0_bits
                            .keys()
                            .map(|bits| {
                                let bits_u128 = u128::from_le_bytes(*bits);
                                if is_v3_plus {
                                ( wmp3_hash(bits_u128) % num_word_buckets, bits_u128, bits)
                                } else {
                                let mut quotient = bits_u128 / u128::from(num_word_buckets);
                                let remainder = (bits_u128 % u128::from(num_word_buckets)) as u32;
                                if quotient >> 96 != 0 {
                                    quotient &= (1u128 << 96) - 1;
                                    // hopefully this does not crash
                                    if written.is_ok() {
                                        written = writeln!(
                                            boxed_stdout_or_stderr(),
                                            "OVERFLOW: 0x{bits_u128:032x}.divmod({num_word_buckets})=[0x{quotient:024x},{remainder}]"
                                        );
                                    }
                                }
                                (remainder, quotient, bits)
                                }
                            })
                            .collect::<Box<_>>();
                    written?;
                    linearized_buckets.sort_unstable();
                    write_u32(&mut ret, num_word_buckets);
                    write_u32(&mut ret, 0);
                    let mut bucket_min_idx = 0;
                    for this_rem in 0..num_word_buckets {
                        let bucket_max_idx = bucket_min_idx + {
                            linearized_buckets[bucket_min_idx..]
                                .iter()
                                .position(|x| x.0 != this_rem)
                                .unwrap_or_else(|| linearized_buckets[bucket_min_idx..].len())
                        };
                        write_u32(&mut ret, u32::try_from(bucket_max_idx)?);
                        bucket_min_idx = bucket_max_idx;
                    }
                    write_u32(&mut ret, u32::try_from(linearized_buckets.len())?);
                    // pretend it was already re-sorted according to remainder order.
                    let mut cum_start_idx = 0;
                    let inline_max = 16u32 / u32::from(this_len);
                    let mut uninlined_len = 0u32;
                    for (_remainder, quotient, bits) in linearized_buckets.iter() {
                        let (start_idx, end_idx) = b0_bits[*bits];
                        let num_elts = end_idx - start_idx;
                        if num_elts <= inline_max {
                            let new_size = ret.len() + 16;
                            for word_idx in start_idx..end_idx {
                                ret.extend(&b0_vec[word_idx as usize].1[..]);
                            }
                            ret.resize(new_size, 0);
                        } else {
                            uninlined_len += num_elts;
                            write_u32(&mut ret, 0);
                            write_u32(&mut ret, 0);
                            write_u32(&mut ret, cum_start_idx * u32::from(this_len));
                            write_u32(&mut ret, num_elts);
                            cum_start_idx += num_elts;
                        }
                        write_u32(&mut ret, *quotient as u32);
                        write_u32(&mut ret, (quotient >> 32) as u32);
                        write_u32(&mut ret, (quotient >> 64) as u32);
                        if is_v3_plus {
                            write_u32(&mut ret, (quotient >> 96) as u32);
                        }
                    }
                    write_u32(&mut ret, uninlined_len);
                    for (_remainder, _quotient, bits) in linearized_buckets.iter() {
                        let (start_idx, end_idx) = b0_bits[*bits];
                        if end_idx - start_idx > inline_max {
                            for word_idx in start_idx..end_idx {
                                ret.extend(&b0_vec[word_idx as usize].1[..]);
                            }
                        }
                    }
                }

                // 1-blank section
                {
                    let mut written = Ok(());
                    let mut linearized_buckets = b1_bits
                            .keys()
                            .map(|bits| {
                                let bits_u128 = u128::from_le_bytes(*bits);
                                if is_v3_plus {
                                    (
                                        wmp3_hash(bits_u128) % num_blank_buckets,
                                        bits_u128,
                                        bits,
                                    )
                                } else {
                                    let mut quotient = bits_u128 / u128::from(num_blank_buckets);
                                    let remainder = (bits_u128 % u128::from(num_blank_buckets)) as u32;
                                    if quotient >> 96 != 0 {
                                        quotient &= (1u128 << 96) - 1;
                                        // hopefully this does not crash
                                        if written.is_ok() {
                                            written = writeln!(
                                                boxed_stdout_or_stderr(),
                                                "OVERFLOW: 0x{bits_u128:032x}.divmod({num_blank_buckets})=[0x{quotient:024x},{remainder}]"
                                            );
                                        }
                                    }
                                    (remainder, quotient, bits)
                                }
                            })
                            .collect::<Box<_>>();
                    written?;
                    linearized_buckets.sort_unstable();
                    write_u32(&mut ret, num_blank_buckets);
                    write_u32(&mut ret, 0);
                    let mut bucket_min_idx = 0;
                    for this_rem in 0..num_blank_buckets {
                        let bucket_max_idx = bucket_min_idx + {
                            linearized_buckets[bucket_min_idx..]
                                .iter()
                                .position(|x| x.0 != this_rem)
                                .unwrap_or_else(|| linearized_buckets[bucket_min_idx..].len())
                        };
                        write_u32(&mut ret, u32::try_from(bucket_max_idx)?);
                        bucket_min_idx = bucket_max_idx;
                    }
                    write_u32(&mut ret, u32::try_from(linearized_buckets.len())?);
                    // pretend it was already re-sorted according to remainder order.
                    for (_remainder, quotient, bits) in linearized_buckets.iter() {
                        let blank_bits = b1_bits[*bits];
                        write_u32(&mut ret, 0);
                        write_u32(&mut ret, 0);
                        write_u32(&mut ret, blank_bits);
                        write_u32(&mut ret, 0);
                        write_u32(&mut ret, *quotient as u32);
                        write_u32(&mut ret, (quotient >> 32) as u32);
                        write_u32(&mut ret, (quotient >> 64) as u32);
                        if is_v3_plus {
                            write_u32(&mut ret, (quotient >> 96) as u32);
                        }
                    }
                }

                // 2-blank section
                {
                    let mut max_word_lookup_results_before_multiplying_len = 0u32;
                    if is_v1 {
                        let mut b2_chars = Vec::<u8>::new(); // even number of elements to be interpreted in pairs.
                        let mut written = Ok(());
                        let mut linearized_buckets = b2_bits
                                .iter()
                                .map(|(bits_from_b2, b1)| {
                                    bits.clone_from(bits_from_b2);
                                    let bits_u128 = u128::from_le_bytes(*bits_from_b2);
                                    let mut quotient =
                                        bits_u128 / u128::from(num_double_blank_buckets);
                                    let remainder =
                                        (bits_u128 % u128::from(num_double_blank_buckets)) as u32;
                                    if quotient >> 96 != 0 {
                                        quotient &= (1u128 << 96) - 1;
                                        // hopefully this does not crash
                                        if written.is_ok() {
                                            written = writeln!(
                                                boxed_stdout_or_stderr(),
                                                "OVERFLOW: 0x{bits_u128:032x}.divmod({num_double_blank_buckets})=[0x{quotient:024x},{remainder}]"
                                            );
                                        }
                                    }
                                    let start_idx = u32::try_from(b2_chars.len())?;
                                    let mut num_words_here = 0u32;
                                    let mut b1 = *b1;
                                    bits[0] -= 1;
                                    while b1 != 0 {
                                        let t1 = b1.trailing_zeros() as u8;
                                        let bit_idx = (t1 >> 1) as usize;
                                        bits[bit_idx] += if t1 & 1 == 0 { 1 } else { 0x10 };
                                        let mut b0 = b1_bits[&bits] & !((1u32 << t1) - 1);
                                        bits[0] -= 1;
                                        while b0 != 0 {
                                            let t0 = b0.trailing_zeros() as u8;
                                            let bit_idx = (t0 >> 1) as usize;
                                            bits[bit_idx] += if t0 & 1 == 0 { 1 } else { 0x10 };
                                            let word_indexes = b0_bits[&bits];
                                            num_words_here += word_indexes.1 - word_indexes.0;
                                            b2_chars.push(t1);
                                            b2_chars.push(t0);
                                            bits[bit_idx] -= if t0 & 1 == 0 { 1 } else { 0x10 };
                                            b0 &= b0 - 1;
                                        }
                                        bits[0] += 1;
                                        bits[bit_idx] -= if t1 & 1 == 0 { 1 } else { 0x10 };
                                        b1 &= b1 - 1;
                                    }
                                    // no need to restore bits[0]
                                    max_word_lookup_results_before_multiplying_len =
                                        max_word_lookup_results_before_multiplying_len
                                            .max(num_words_here);
                                    let end_idx = u32::try_from(b2_chars.len())?;
                                    Ok((remainder, quotient, start_idx, end_idx))
                                })
                                .collect::<error::Returns<Box<[_]>>>()?;
                        written?;
                        linearized_buckets.sort_unstable();
                        write_u32(&mut ret, num_double_blank_buckets);
                        write_u32(&mut ret, 0);
                        let mut bucket_min_idx = 0;
                        for this_rem in 0..num_double_blank_buckets {
                            let bucket_max_idx = bucket_min_idx + {
                                linearized_buckets[bucket_min_idx..]
                                    .iter()
                                    .position(|x| x.0 != this_rem)
                                    .unwrap_or_else(|| linearized_buckets[bucket_min_idx..].len())
                            };
                            write_u32(&mut ret, u32::try_from(bucket_max_idx)?);
                            bucket_min_idx = bucket_max_idx;
                        }
                        write_u32(&mut ret, u32::try_from(linearized_buckets.len())?);
                        // pretend it was already re-sorted according to remainder order.
                        let mut cum_start_idx = 0;
                        let mut uninlined_len = 0u32;
                        for (_remainder, quotient, start_idx, end_idx) in linearized_buckets.iter()
                        {
                            let num_elts = end_idx - start_idx;
                            if !never_inline_b2 && num_elts <= 16 {
                                let new_size = ret.len() + 16;
                                ret.extend(&b2_chars[*start_idx as usize..*end_idx as usize]);
                                ret.resize(new_size, 0);
                            } else {
                                uninlined_len += num_elts;
                                max_blank_pair_results = max_blank_pair_results.max(num_elts); // already * 2
                                write_u32(&mut ret, 0);
                                write_u32(&mut ret, 0);
                                write_u32(&mut ret, cum_start_idx); // already * 2
                                write_u32(&mut ret, num_elts >> 1); // here / 2
                                cum_start_idx += num_elts;
                            }
                            write_u32(&mut ret, *quotient as u32);
                            write_u32(&mut ret, (quotient >> 32) as u32);
                            write_u32(&mut ret, (quotient >> 64) as u32);
                        }
                        write_u32(&mut ret, uninlined_len >> 1); // here / 2
                        for (_remainder, _quotient, start_idx, end_idx) in linearized_buckets.iter()
                        {
                            if never_inline_b2 || end_idx - start_idx > 16 {
                                ret.extend(&b2_chars[*start_idx as usize..*end_idx as usize]);
                            }
                        }
                    } else {
                        let mut written = Ok(());
                        let mut linearized_buckets = b2_bits
                                .iter()
                                .map(|(key_bits, val_bits)| {
                                    // this part is only to compute that max_word_lookup_results value.
                                    let mut num_words_here = 0u32;
                                    let mut b1 = *val_bits;
                                    bits.clone_from(key_bits);
                                    bits[0] -= 1;
                                    while b1 != 0 {
                                        let t1 = b1.trailing_zeros() as u8;
                                        let bit_idx = (t1 >> 1) as usize;
                                        bits[bit_idx] += if t1 & 1 == 0 { 1 } else { 0x10 };
                                        let mut b0 = b1_bits[&bits] & !((1u32 << t1) - 1);
                                        bits[0] -= 1;
                                        while b0 != 0 {
                                            let t0 = b0.trailing_zeros() as u8;
                                            let bit_idx = (t0 >> 1) as usize;
                                            bits[bit_idx] += if t0 & 1 == 0 { 1 } else { 0x10 };
                                            let word_indexes = b0_bits[&bits];
                                            num_words_here += word_indexes.1 - word_indexes.0;
                                            bits[bit_idx] -= if t0 & 1 == 0 { 1 } else { 0x10 };
                                            b0 &= b0 - 1;
                                        }
                                        bits[0] += 1;
                                        bits[bit_idx] -= if t1 & 1 == 0 { 1 } else { 0x10 };
                                        b1 &= b1 - 1;
                                    }
                                    // no need to restore bits[0]
                                    max_word_lookup_results_before_multiplying_len =
                                        max_word_lookup_results_before_multiplying_len
                                            .max(num_words_here);

                                    // now compute the thing
                                    let bits_u128 = u128::from_le_bytes(*key_bits);
                                    if is_v3_plus {
                                        (
                                            wmp3_hash(bits_u128) % num_double_blank_buckets,
                                            bits_u128,
                                            key_bits,
                                        )
                                    } else {
                                        let mut quotient =
                                            bits_u128 / u128::from(num_double_blank_buckets);
                                        let remainder =
                                            (bits_u128 % u128::from(num_double_blank_buckets)) as u32;
                                        if quotient >> 96 != 0 {
                                            quotient &= (1u128 << 96) - 1;
                                            // hopefully this does not crash
                                            if written.is_ok() {
                                                written = writeln!(
                                                    boxed_stdout_or_stderr(),
                                                    "OVERFLOW: 0x{bits_u128:032x}.divmod({num_double_blank_buckets})=[0x{quotient:024x},{remainder}]"
                                                );
                                            }
                                        }
                                        (remainder, quotient, key_bits)
                                    }
                                })
                                .collect::<Box<_>>();
                        written?;
                        linearized_buckets.sort_unstable();
                        write_u32(&mut ret, num_double_blank_buckets);
                        write_u32(&mut ret, 0);
                        let mut bucket_min_idx = 0;
                        for this_rem in 0..num_double_blank_buckets {
                            let bucket_max_idx = bucket_min_idx + {
                                linearized_buckets[bucket_min_idx..]
                                    .iter()
                                    .position(|x| x.0 != this_rem)
                                    .unwrap_or_else(|| linearized_buckets[bucket_min_idx..].len())
                            };
                            write_u32(&mut ret, u32::try_from(bucket_max_idx)?);
                            bucket_min_idx = bucket_max_idx;
                        }
                        write_u32(&mut ret, u32::try_from(linearized_buckets.len())?);
                        // pretend it was already re-sorted according to remainder order.
                        for (_remainder, quotient, bits) in linearized_buckets.iter() {
                            let blank_bits = b2_bits[*bits];
                            write_u32(&mut ret, 0);
                            write_u32(&mut ret, 0);
                            write_u32(&mut ret, blank_bits);
                            write_u32(&mut ret, 0);
                            write_u32(&mut ret, *quotient as u32);
                            write_u32(&mut ret, (quotient >> 32) as u32);
                            write_u32(&mut ret, (quotient >> 64) as u32);
                            if is_v3_plus {
                                write_u32(&mut ret, (quotient >> 96) as u32);
                            }
                        }
                    }
                    max_word_lookup_results = max_word_lookup_results
                        .max(max_word_lookup_results_before_multiplying_len * u32::from(this_len));
                }
            }
            ret[2..6].copy_from_slice(&max_word_lookup_results.to_le_bytes());
            if is_v1 {
                ret[6..10].copy_from_slice(&max_blank_pair_results.to_le_bytes());
            }
            // binary output
            write_out(&out, &ret)?;
            Ok(())
        }
        Task::KlvKwgExtract { leaves, out } => {
            let klv_bytes = &read_to_end(&mut make_reader(&leaves)?)?;
            check_klv(klv_bytes, None)?;
            let parts = parse_klv(klv_bytes)?;
            // binary output
            write_out(&out, parts.kwg_bytes)?;
            Ok(())
        }
        Task::KwgHitcheck {
            graph_file,
            cls,
            csa,
            ncs,
            out,
            graph,
        } => {
            let kwg_bytes = &graph_file.load(None)?;
            let initial_idx = if matches!(graph, Graph::Gaddag) { 1 } else { 0 };
            let mut ret = String::new();
            kwg_hitcheck(&mut ret, kwg_bytes, initial_idx, cls, csa, ncs)?;
            write_out(&out, ret.as_bytes())?;
            Ok(())
        }
        Task::QuackleMakeSuperleaves { leaves, out } => {
            let reader = &KbwgReader {};
            let klv_bytes = &check_klv(&read_to_end(&mut make_reader(&leaves)?)?, None)?;
            let parts = parse_klv(klv_bytes)?;
            let kwg_bytes = parts.kwg_bytes;
            let mut r = parts.r;
            let is_klv2 = parts.is_klv2;
            let mut ret = Vec::new();
            iter_dawg(
                DawgSource {
                    a: &QuackleLeavesAlphabetLabel {},
                    r: reader,
                    b: kwg_bytes,
                    initial_idx: reader.arc_index(kwg_bytes, 0),
                    blank_str: Some("\x01"),
                },
                &mut |s: &str| {
                    let float_leave = read_leave_value(klv_bytes, &mut r, is_klv2)?;
                    let rounded_leave = (float_leave * 256.0).round();
                    if !(f32::from(i16::MIN)..=f32::from(i16::MAX)).contains(&rounded_leave) {
                        return Err(format!("leave for {s:?} does not fit in i16").into());
                    }
                    let int_leave = (rounded_leave as i16) ^ 0x8000u16 as i16;
                    let slen = s.len();
                    ret.reserve(slen + 3);
                    ret.push(u8::try_from(slen)?);
                    ret.extend(s.bytes());
                    ret.extend(int_leave.to_le_bytes());
                    Ok(())
                },
                &mut default_in,
                &mut default_out,
            )?;
            if r != klv_bytes.len() {
                return Err("too many leaves".into());
            }
            // binary output
            write_out(&out, &ret)?;
            Ok(())
        }
        Task::QuackleSuperleaves { superleaves, out } => {
            let bytes = &read_to_end(&mut make_reader(&superleaves)?)?;
            let mut csv_out = csv::Writer::from_writer(make_writer(&out)?);
            let mut i = 0;
            let mut s = String::new();
            let mut value_text = String::new();
            while i < bytes.len() {
                let l = bytes[i] as usize;
                if i + l + 3 > bytes.len() {
                    return Err("out of bounds".into());
                }
                s.clear();
                for j in 1..=l {
                    let c = bytes[i + j];
                    if c == 1 {
                        s.push('?');
                    } else if (5..=30).contains(&c) {
                        s.push((c + (b'A' - 5)) as char);
                    } else {
                        return Err("invalid tile".into());
                    }
                }
                i += l + 3;
                klv::value_text_into(
                    f32::from(read_le_u16(bytes, i - 2)) * (1.0 / 256.0) - 128.0,
                    &mut value_text,
                );
                csv_out.serialize((&s, &value_text))?;
            }
            csv_out.into_inner().map_err(|e| e.into_error())?.done()?;
            Ok(())
        }
        Task::Quackle { dawg, out, small } => {
            if small {
                do_quackle(&dawg, &out, |p| QuackleSmallReader { offset: p })
            } else {
                do_quackle(&dawg, &out, |p| QuackleReader { offset: p })
            }
        }
        Task::Zyzzyva { dwg, out } => {
            let bytes = &read_to_end(&mut make_reader(&dwg)?)?;
            if 0x8 > bytes.len() {
                return Err("out of bounds".into());
            }
            dump_dawg(
                &out,
                &LexpertAlphabetLabel {},
                &ZyzzyvaReader {},
                bytes,
                1,
                None,
            )
        }
        Task::Lexpert { lxd, out } => {
            let bytes = &read_to_end(&mut make_reader(&lxd)?)?;
            if 0x4c > bytes.len() {
                return Err("out of bounds".into());
            }
            dump_dawg(
                &out,
                &LexpertAlphabetLabel {},
                &LexpertReader {},
                bytes,
                2,
                None,
            )
        }
        Task::StatsZt => {
            let mut ret = String::new();
            for ci in [0.8f64, 0.85, 0.9, 0.95, 0.99, 0.995, 0.999] {
                writeln!(
                    ret,
                    "{:4.1}% {}",
                    ci * 100.0,
                    stats::NormalDistribution::reverse_ci(ci)
                )?;
            }
            ret.push('\n');
            let cumulative_normal_density = stats::NormalDistribution::cumulative_normal_density;
            for y in (35..=50).rev().step_by(5) {
                let v = y as f32 * -0.1;
                writeln!(ret, "{:4.1} {}", v, cumulative_normal_density(v.into()))?;
            }
            for y in (0..=34i32).rev() {
                write!(ret, "{:4.1}", y as f32 * -0.1)?;
                for x in 0..=9 {
                    let v = (y * 10 + x) as f32 * -0.01;
                    //write!(ret, " {:5.2}", v)?;
                    write!(ret, " {:6.4}", cumulative_normal_density(v.into()))?;
                }
                ret.push('\n');
            }
            ret.push('\n');
            for y in 0..=34i32 {
                write!(ret, "{:4.1}", y as f32 * 0.1)?;
                for x in 0..=9 {
                    let v = (y * 10 + x) as f32 * 0.01;
                    //write!(ret, " {:5.2}", v)?;
                    write!(ret, " {:6.4}", cumulative_normal_density(v.into()))?;
                }
                ret.push('\n');
            }
            for y in (35..=50).step_by(5) {
                let v = y as f32 * 0.1;
                writeln!(ret, "{:4.1} {}", v, cumulative_normal_density(v.into()))?;
            }
            write!(std::io::stdout(), "{ret}")?;
            Ok(())
        }
    }
}

// note: kwg in legacy layout is reported to be slower than the newer layouts.
// this cache simulation contradicts that observation. can someone explain?
#[inline]
fn kwg_hitcheck(
    ret: &mut String,
    b: &[u8],
    initial_idx: usize,
    cache_line_size: u32,
    cache_set_associativity: u32,
    num_cache_sets: u32,
) -> error::Returns<()> {
    let r = &KbwgReader {};
    if cache_line_size == 0 || cache_set_associativity == 0 || num_cache_sets == 0 {
        return Err("a cache has lines, ways and sets of 1 or more".into());
    }
    struct Cache {
        cache_line_size: u32,
        cache_set_associativity: u32,
        num_cache_sets: u32,
        misses: u64,
        prefetches: u64,
        cache_set_content: Vec<Vec<usize>>,
    }

    impl Cache {
        #[inline(always)]
        fn visit(&mut self, ret: &mut String, p: usize) -> error::Returns<()> {
            let byte_idx = p << 2; // because p is an idx to u32.
            let cache_line_idx = byte_idx / self.cache_line_size as usize; // these are cached together.
            let cache_set_idx = cache_line_idx % self.num_cache_sets as usize; // it can only go here.
            let mut cache_set = &mut self.cache_set_content[cache_set_idx];
            if let Some(pos) = cache_set.iter().rposition(|&x| x == cache_line_idx) {
                // to simulate FIFO instead of LRU, disable this by changing < to >.
                if pos < cache_set.len() - 1 {
                    cache_set.remove(pos);
                    cache_set.push(cache_line_idx);
                }
            } else {
                if cache_set.len() >= self.cache_set_associativity as usize {
                    cache_set.remove(0); // remove least recently used.
                }
                cache_set.push(cache_line_idx);
                self.misses += 1;
                writeln!(
                    ret,
                    "{p:7} {byte_idx:6x} {cache_line_idx:5x} {cache_set_idx:2x} {cache_set:x?}"
                )?;
            }
            // if the previous cache set contains the previous cache line,
            // prefetch the following cache set.
            let prev_cache_line_idx = cache_line_idx.saturating_sub(1);
            let prev_cache_set_idx = prev_cache_line_idx % self.num_cache_sets as usize; // it can only go here.
            cache_set = &mut self.cache_set_content[prev_cache_set_idx];
            if cache_set.contains(&prev_cache_line_idx) {
                let next_cache_line_idx = cache_line_idx.saturating_add(1);
                let next_cache_set_idx = next_cache_line_idx % self.num_cache_sets as usize; // it can only go here.
                cache_set = &mut self.cache_set_content[next_cache_set_idx];
                if let Some(next_pos) = cache_set.iter().rposition(|&x| x == next_cache_line_idx) {
                    // to simulate FIFO instead of LRU, disable this by changing < to >.
                    if next_pos < cache_set.len() - 1 {
                        cache_set.remove(next_pos);
                        cache_set.push(next_cache_line_idx);
                    }
                } else {
                    if cache_set.len() >= self.cache_set_associativity as usize {
                        cache_set.remove(0); // remove least recently used.
                    }
                    cache_set.push(next_cache_line_idx);
                    self.prefetches += 1;
                    writeln!(
                        ret,
                        "{:7} {:6} {:5x} {:2x} {:x?}",
                        p, "pre", next_cache_line_idx, next_cache_set_idx, cache_set
                    )?;
                }
            }
            Ok(())
        }
    }

    let mut c = Cache {
        cache_line_size,
        cache_set_associativity,
        num_cache_sets,
        misses: 0,
        prefetches: 0,
        cache_set_content: Vec::with_capacity(num_cache_sets as usize),
    };
    for _ in 0..num_cache_sets {
        c.cache_set_content
            .push(Vec::with_capacity(cache_set_associativity as usize));
    }

    struct Env<'a, R: WgReader> {
        ret: &'a mut String,
        r: &'a R,
        b: &'a [u8],
        c: &'a mut Cache,
    }
    fn iter<R: WgReader>(env: &mut Env<'_, R>, mut p: usize) -> error::Returns<()> {
        loop {
            if p >= env.r.len(env.b) {
                return Err("out of bounds".into());
            }
            env.c.visit(env.ret, p)?;
            if env.r.arc_index(env.b, p) != 0 {
                iter(env, env.r.arc_index(env.b, p))?;
                env.c.visit(env.ret, p)?; // is_end is usually read after returning.
            }
            if env.r.is_end(env.b, p) {
                break;
            }
            p += 1;
        }
        Ok(())
    }
    if initial_idx >= r.len(b) {
        return Err("out of bounds".into());
    }
    iter(
        &mut Env {
            ret,
            r,
            b,
            c: &mut c,
        },
        initial_idx,
    )?;

    writeln!(
        ret,
        "cache: {} misses, {} prefetches",
        c.misses, c.prefetches
    )?;

    Ok(())
}

// naive algorithm.
#[inline]
fn next_prime(mut x: u32) -> error::Returns<u32> {
    if x <= 2 {
        return Ok(2);
    }
    if x & 1 == 0 {
        x += 1
    }
    if x <= 7 {
        return Ok(x);
    }
    loop {
        let mut j = 3;
        while !x.is_multiple_of(j) {
            j += 2;
            if j > x / j {
                return Ok(x);
            }
        }
        x = x
            .checked_add(2)
            .ok_or("no representable prime bucket count")?;
    }
}

#[derive(Clone, clap::ValueEnum)]
enum Graph {
    Dawg,
    Gaddag,
}

#[derive(Clone, clap::ValueEnum)]
enum WmpVersion {
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    #[value(name = "3")]
    Three,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
struct WordGraph {
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(help = "the word graph")]
    kwg: String,
}

impl WordGraph {
    // the graph read in kbwg's layout, the one read walks: a kwg's nodes
    // repacked as it loads; then loaded and counted by the library, which
    // refuses one that is cut short, points outside itself, or loops. One with
    // tiles past the alphabet a task reads it with is refused here too
    #[inline]
    fn load(&self, alphabet: Option<&alphabet::Alphabet>) -> error::Returns<Vec<u8>> {
        Ok(self.load_with_graph(alphabet)?.0)
    }

    fn load_with_graph(
        &self,
        alphabet: Option<&alphabet::Alphabet>,
    ) -> error::Returns<(Vec<u8>, kwg::Kwg<kwg::Node24>)> {
        let mut bytes = read_to_end(&mut make_reader(&self.kwg)?)?;
        if !self.kbwg {
            kwg::repack_in_place::<kwg::Node22, kwg::Node24>(&mut bytes)?;
        }
        let kwg = kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&bytes)?;
        kwg.count_words_alloc()?;
        if let Some(alphabet) = alphabet
            && !kwg.fits_alphabet(alphabet.len())
        {
            return Err(format!(
                "{} has tiles past these tiles' {}",
                self.kwg,
                alphabet.len()
            )
            .into());
        }
        Ok((bytes, kwg))
    }

    // the graph a Woadwage task reads: under jumbled rules, a dawg of
    // alphagrams, made of the words of a graph that is not one, as each
    // program makes the graph its rules need
    fn load_for_woadwage(
        &self,
        alphabet: &alphabet::Alphabet,
        jumbled: bool,
    ) -> error::Returns<kwg::Kwg<kwg::Node24>> {
        let (_, graph) = self.load_with_graph(Some(alphabet))?;
        if jumbled && !graph.dawg_holds_alphagrams() {
            movegen::kad_of(&graph)
        } else {
            Ok(graph)
        }
    }
}

#[derive(clap::Subcommand)]
#[command(defer = true)]
enum Task {
    #[command(about = "print a file's length and digest, as a run line prints them")]
    Hash {
        #[arg(help = "the file to hash (- for stdin)")]
        input: String,
    },
    #[command(about = "read klv/klv2 file")]
    Klv {
        #[arg(
            long = "klv-format",
            value_name = "N",
            value_parser = ["16"],
            help = "16 for a klv16 (magpie-retro); a klv and a klv2 are told apart by their content"
        )]
        klv: Option<String>,
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the csv to write")]
        out: String,
    },
    #[command(
        about = "read .krt (a rack table), its tiles labeled by --tiles or --tiles-file (--tiles decimal or --tiles hex for their numbers)"
    )]
    Krt {
        #[arg(help = "the rack table")]
        krt: String,
        #[arg(help = "the racks to write")]
        out: String,
    },
    #[command(about = "read kwg/kad file (dawg, or gaddag)")]
    #[command(arg(wolges::twin!(blanks, "no-blanks")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    Kwg {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(long, value_enum, default_value = "dawg", help = "the half to read")]
        graph: Graph,
        #[arg(
            long,
            help = "allow ? (tile 0), such as for klv-kwg-extract's output (dawg only)"
        )]
        #[arg(overrides_with = "blanks_twin")]
        blanks: bool,
    },
    #[command(about = "read kwg file for human inspection")]
    #[command(arg(wolges::twin!(blanks, "no-blanks")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgNodes {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the nodes to write")]
        out: String,
        #[arg(
            long,
            help = "tile 0 as ?, not @, such as for klv-kwg-extract's output (dawg only)"
        )]
        #[arg(overrides_with = "blanks_twin")]
        blanks: bool,
    },
    #[command(about = "read kwg file (dawg) by probability (output format subject to changes)")]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgProb {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
    },
    #[command(about = "show raw probability")]
    Prob {
        #[arg(required = true, help = "the words")]
        words: Vec<String>,
    },
    #[command(name = "klv-anagram-", about = "list all leaves with subanagram")]
    KlvAnagramSub {
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the leaves to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(name = "klv-anagram", about = "list all leaves with anagram")]
    KlvAnagram {
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the leaves to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(name = "klv-anagram+", about = "list all leaves with superanagram")]
    KlvAnagramSuper {
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the leaves to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(
        name = "kwg-anagram-",
        about = "list all words with subanagram (using dawg)"
    )]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgAnagramSub {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(
        name = "kwg-anagram",
        about = "list all words with anagram (using dawg)"
    )]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgAnagram {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(
        name = "kwg-anagram+",
        about = "list all words with superanagram (using dawg)"
    )]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgAnagramSuper {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
    },
    #[command(about = "list Woadwage words using all the rack's tiles")]
    #[command(arg(wolges::twin!(jumbled, "no-jumbled")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    WoadwageAnagram {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(help = "the rack, for example A?AC")]
        rack: String,
        #[arg(
            long,
            help = "under jumbled Woadwage rules, as a word's alphagram or two joined by + (a kwg's words made into a kad)"
        )]
        #[arg(overrides_with = "jumbled_twin")]
        jumbled: bool,
    },
    #[command(about = "check Woadwage words using the dictionary's dawg")]
    #[command(arg(wolges::twin!(jumbled, "no-jumbled")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    WoadwageCheck {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(required = true, help = "the words")]
        words: Vec<String>,
        #[arg(
            long,
            help = "under jumbled Woadwage rules, a part any arrangement of a word (a kwg's words made into a kad)"
        )]
        #[arg(overrides_with = "jumbled_twin")]
        jumbled: bool,
    },
    #[command(about = "checks if all words are valid (using dawg)")]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    KwgCheck {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(required = true, help = "the words")]
        words: Vec<String>,
    },
    #[command(name = "q2-ort", about = "read .ort (format subject to change)")]
    Q2Ort {
        #[arg(help = "the ort")]
        ort: String,
        #[arg(help = "the csv to write")]
        out: String,
    },
    #[command(
        name = "make-q2-ort",
        about = "generate .ort with the given num_buckets (ideally prime eg 5297687)"
    )]
    MakeQ2Ort {
        #[arg(help = "the csv")]
        csv: String,
        #[arg(help = "the ort to write")]
        out: String,
        #[arg(help = "the number of buckets")]
        num_buckets: std::num::NonZeroU32,
    },
    #[command(about = "read .wmp (format subject to change)")]
    Wmp {
        #[arg(help = "the wmp")]
        wmp: String,
        #[arg(help = "the text to write")]
        out: String,
    },
    #[command(about = "read .wmp words (format subject to change)")]
    WmpWords {
        #[arg(help = "the wmp")]
        wmp: String,
        #[arg(help = "the words to write")]
        out: String,
    },
    #[command(about = "generate .wmp")]
    #[command(arg(wolges::twin!(overflow, "no-overflow")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    MakeWmp {
        #[arg(help = "the words, one a line")]
        word_list: String,
        #[arg(help = "the wmp to write")]
        out: String,
        #[arg(
            long = "wmp-format",
            value_name = "N",
            value_enum,
            default_value = "3",
            help = "the wmp version"
        )]
        wmp: WmpVersion,
        #[arg(
            long,
            help = "allow overflows (for 1, also disable 2-blank inlining; nothing for 3)"
        )]
        #[arg(overrides_with = "overflow_twin")]
        overflow: bool,
    },
    #[command(about = "just copy out the kwg for further analysis")]
    KlvKwgExtract {
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the kwg to write")]
        out: String,
    },
    #[command(
        about = "check dawg cache hit rate",
        after_help = concat!(
            "cls = cache line size, 64 is typical.
csa = cache set associativity, e.g. 8 for 8-way set associativity.
ncs = number of cache sets = L1D cache size / cores / csa / cls.
example for i7-8700B (192 kB, 6 cores, 8-way set assoc): 64 8 64.",
            "\n\n",
            wolges::twins_help!()
        )
    )]
    KwgHitcheck {
        #[command(flatten)]
        graph_file: WordGraph,
        #[arg(help = "cache line size")]
        cls: u32,
        #[arg(help = "cache set associativity")]
        csa: u32,
        #[arg(help = "number of cache sets")]
        ncs: u32,
        #[arg(help = "the report to write")]
        out: String,
        #[arg(long, value_enum, default_value = "dawg", help = "the half to check")]
        graph: Graph,
    },
    #[command(about = "read klv/klv2 file, save quackle superleaves (english/french)")]
    QuackleMakeSuperleaves {
        #[arg(value_name = "KLV", help = "the klv")]
        leaves: String,
        #[arg(help = "the superleaves to write")]
        out: String,
    },
    #[command(about = "read quackle superleaves (english/french)")]
    QuackleSuperleaves {
        #[arg(help = "the superleaves")]
        superleaves: String,
        #[arg(help = "the csv to write")]
        out: String,
    },
    #[command(about = "read quackle dawg")]
    #[command(arg(wolges::twin!(small, "no-small")))]
    #[command(after_help = wolges::flags::TWINS_HELP)]
    Quackle {
        #[arg(help = "the dawg")]
        dawg: String,
        #[arg(help = "the words to write")]
        out: String,
        #[arg(
            long,
            help = "a quackle small dawg (for example, TWL-only words in older CSW files)"
        )]
        #[arg(overrides_with = "small_twin")]
        small: bool,
    },
    #[command(about = "read zyzzyva dawg")]
    Zyzzyva {
        #[arg(help = "the dwg")]
        dwg: String,
        #[arg(help = "the words to write")]
        out: String,
    },
    #[command(about = "read lexpert dawg")]
    Lexpert {
        #[arg(help = "the lxd")]
        lxd: String,
        #[arg(help = "the words to write")]
        out: String,
    },
    #[command(about = "experimental statistics exploration showing the Z table")]
    StatsZt,
}

#[derive(clap::Parser)]
#[command(
    about = "read word graphs, klvs, and other word and leave files",
    version = wolges::VERSION,
    arg_required_else_help = true,
    after_help = concat!(
        "a task that reads tiles takes them by --tiles, bundled tiles such as
english, french, super-english, or hex, as in --tiles english kwg words.kwg
words.txt, or by --tiles-file, a file in the form of src/alphabets/*.txt.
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

fn main() -> error::Returns<()> {
    let cli: Cli = clap::Parser::parse();
    let t0 = std::time::Instant::now();
    do_task(cli.task, || {
        alphabet::make_alphabet_named_or_from_file(
            cli.tiles.as_deref(),
            cli.tiles_file.as_deref().map(std::path::Path::new),
            &|path| Ok(std::fs::read_to_string(path)?),
        )
    })?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[inline]
    fn a_task_switch_takes_its_twin() {
        let jumbled = |first: &str, then: &str| {
            let words = ["read", "woadwage-check", first, then, "g.kad", "A"];
            match <Cli as clap::Parser>::try_parse_from(words).unwrap().task {
                Task::WoadwageCheck { jumbled, .. } => jumbled,
                _ => panic!("not woadwage-check"),
            }
        };
        assert!(!jumbled("--jumbled", "--no-jumbled"));
        assert!(jumbled("--no-jumbled", "--jumbled"));
    }

    #[test]
    #[inline]
    fn overflow_changes_nothing_in_a_wmp3() {
        let dir = format!(
            "{}/target/make_wmp-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let words = format!("{dir}/words");
        std::fs::write(&words, "QI\nZA\nQUA\n").unwrap();
        let made = |overflow, name: &str| {
            let out = format!("{dir}/{name}");
            do_task(
                Task::MakeWmp {
                    word_list: words.clone(),
                    out: out.clone(),
                    wmp: WmpVersion::Three,
                    overflow,
                },
                || Ok(alphabet::make_english_alphabet()),
            )
            .unwrap();
            let bytes = std::fs::read(&out).unwrap();
            std::fs::remove_file(&out).unwrap();
            bytes
        };
        assert_eq!(made(true, "with"), made(false, "without"));
        std::fs::remove_file(&words).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    #[inline]
    fn a_rack_table_prints_a_line_a_rack() {
        // racks of 2 from a bag of one tile 0 and two tile 1: by rank 1,1 (3
        // subracks) and 0,1 (4), each with its order as it is held
        let krt = [2, 2, 1, 2, 2, 3, 2, 1, 0, 3, 2, 1, 0];
        let printed = |alphabet: &alphabet::Alphabet| {
            let mut out = Vec::new();
            do_krt(&krt, alphabet, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let header = "rack size 2\ntile kinds 2\ntile counts 1 2\n";
        assert_eq!(
            printed(&alphabet::make_english_alphabet()),
            format!("{header}0 AA 3 2 1 0\n1 ?A 4 3 2 1 0\n")
        );
        assert_eq!(
            printed(&alphabet::make_decimal_alphabet()),
            format!("{header}0 [1][1] 3 2 1 0\n1 [0][1] 4 3 2 1 0\n")
        );
        assert_eq!(
            printed(&alphabet::make_hex_alphabet()),
            format!("{header}0 0101 3 2 1 0\n1 0001 4 3 2 1 0\n")
        );
    }

    #[test]
    #[inline]
    fn a_word_list_reads_the_same_whatever_its_line_endings() {
        let english = alphabet::make_english_alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(&english);
        let want = read_machine_words_sorted_by_length(&reader, "QI\nZA\nQUA\n").unwrap();
        assert_eq!(want.len(), 3);
        for words in ["QI\r\nZA\r\nQUA\r\n", "QI\rZA\rQUA\r"] {
            assert_eq!(
                read_machine_words_sorted_by_length(&reader, words).unwrap(),
                want,
                "{words:?}"
            );
        }
    }
}
