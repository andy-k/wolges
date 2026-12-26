// Copyright (C) 2020-2026 Andy Kurnia.

use std::io::Write;
use wolges::kwg::Node;
use wolges::{alphabet, bites, error, fash, kwg, text};

#[inline(always)]
fn print_dawg<N: kwg::Node>(a: &alphabet::Alphabet, g: &kwg::Kwg<N>) -> error::Returns<()> {
    struct Env<'a, N: kwg::Node> {
        a: &'a alphabet::Alphabet,
        g: &'a kwg::Kwg<N>,
        s: &'a mut String,
    }
    fn iter<N: kwg::Node>(env: &mut Env<'_, N>, mut p: i32) -> error::Returns<()> {
        let l = env.s.len();
        loop {
            let t = env.g.node(p)?.tile();
            env.s.push_str(if t == 0 {
                env.a
                    .of_rack(0)
                    .ok_or("the word graph has a tile the alphabet lacks")?
            } else if t & 0x80 == 0 {
                env.a
                    .of_board(t)
                    .ok_or("the word graph has a tile the alphabet lacks")?
            } else {
                return Err("the word graph has a blank".into());
            });
            if env.g.node(p)?.accepts() {
                writeln!(std::io::stdout(), "{}", env.s)?;
            }
            if env.g.node(p)?.arc_index() != 0 {
                iter(env, env.g.node(p)?.arc_index())?;
            }
            env.s.truncate(l);
            if env.g.node(p)?.is_end() {
                break;
            }
            p += 1;
        }
        Ok(())
    }
    iter(
        &mut Env {
            a,
            g,
            s: &mut String::new(),
        },
        g.node(0)?.arc_index(),
    )
}

// parses '#' as 0
#[inline(always)]
fn parse_embedded_words_board(
    alphabet_reader: &alphabet::AlphabetReader,
    s: &str,
    v: &mut Vec<u8>,
) -> error::Returns<()> {
    v.clear();
    if !s.is_empty() {
        v.reserve(s.len());
        let sb = s.as_bytes();
        let mut ix = 0;
        while ix < sb.len() {
            if let Some((tile, end_ix)) = alphabet_reader.next_tile(sb, ix) {
                v.push(tile);
                ix = end_ix;
            } else if sb[ix] == b'#' {
                v.push(0);
                ix += 1;
            } else {
                wolges::return_error!(format!(
                    "invalid tile after {} in {s}",
                    error::Quoted(&s[..ix]),
                    s = error::Quoted(&s)
                ));
            }
        }
    }
    Ok(())
}

// x.sqrt().floor(), works with usize::MAX edge case too
#[inline(always)]
fn isqrt(x: usize) -> usize {
    let lz = usize::leading_zeros(x);
    let mut bit = 1 << ((usize::BITS - lz - u32::from(lz == 0)) >> 1);
    let mut ret = bit;
    loop {
        if ret * ret > x {
            ret ^= bit;
        }
        bit >>= 1;
        if bit == 0 {
            break;
        }
        ret |= bit;
    }
    ret
}

struct EmbeddedWordsFinder {
    q_tile: Option<u8>,
    u_tile: Option<u8>,
    rows: usize,
    cols: usize,
    ubuf: Vec<bool>,
    wbuf: Vec<u8>,
}

struct FindEmbeddedWordParams<'a, M: Fn(usize) -> i8, F: FnMut(&[u8], i8), N: kwg::Node> {
    board: &'a [u8],
    kwg: &'a kwg::Kwg<N>,
    get_multiplier_at: &'a M,
    record_finding: &'a mut F,
}

impl EmbeddedWordsFinder {
    fn new(q_tile: Option<u8>, u_tile: Option<u8>) -> Self {
        Self {
            q_tile,
            u_tile,
            rows: 0,
            cols: 0,
            ubuf: Vec::new(),
            wbuf: Vec::new(),
        }
    }

    fn resize(&mut self, rows: usize, cols: usize) {
        self.rows = rows;
        self.cols = cols;
        self.ubuf.clear();
        self.wbuf.clear();
        self.ubuf.resize(rows * cols, false);
    }

    fn iter_embedded_words<M: Fn(usize) -> i8, F: FnMut(&[u8], i8), N: kwg::Node>(
        &mut self,
        params: &mut FindEmbeddedWordParams<'_, M, F, N>,
        row: usize,
        col: usize,
        mut p: i32,
        mut multiplier: i8,
    ) {
        if row >= self.rows || col >= self.cols {
            return;
        }
        let idx = row * self.cols + col;
        if self.ubuf[idx] {
            return;
        }
        let tile = params.board[idx];
        if tile == 0 {
            return;
        }
        p = params.kwg.seek(p, tile);
        if p <= 0 {
            return;
        }
        let orig_len = self.wbuf.len();
        self.ubuf[idx] = true;
        self.wbuf.push(tile);
        multiplier *= (params.get_multiplier_at)(idx);
        let node = params.kwg.0[p.cast_unsigned() as usize];
        if node.accepts() {
            (params.record_finding)(&self.wbuf, multiplier);
        }
        if node.arc_index() != 0 {
            for dr in -1..=1 {
                for dc in -1..=1 {
                    self.iter_embedded_words(
                        params,
                        (row as isize + dr) as usize,
                        (col as isize + dc) as usize,
                        p,
                        multiplier,
                    );
                }
            }
        }
        if matches!(self.q_tile, Some(q_tile) if q_tile == tile)
            && let Some(u_tile) = self.u_tile
        {
            p = params.kwg.seek(p, u_tile);
            if p > 0 {
                self.wbuf.push(u_tile);
                let node = params.kwg.0[p.cast_unsigned() as usize];
                if node.accepts() {
                    (params.record_finding)(&self.wbuf, multiplier);
                }
                if node.arc_index() != 0 {
                    for dr in -1..=1 {
                        for dc in -1..=1 {
                            self.iter_embedded_words(
                                params,
                                (row as isize + dr) as usize,
                                (col as isize + dc) as usize,
                                p,
                                multiplier,
                            );
                        }
                    }
                }
            }
        }
        self.wbuf.truncate(orig_len);
        self.ubuf[idx] = false;
    }

    #[inline(always)]
    fn find_embedded_words<M: Fn(usize) -> i8, F: FnMut(&[u8], i8), N: kwg::Node>(
        &mut self,
        params: &mut FindEmbeddedWordParams<'_, M, F, N>,
    ) {
        for r in 0..self.rows {
            for c in 0..self.cols {
                self.iter_embedded_words(params, r, c, 0, 1);
            }
        }
    }
}

#[inline(always)]
fn test_find_embedded_words<'a, N: kwg::Node>(
    alphabet: &alphabet::Alphabet,
    kwg: &kwg::Kwg<N>,
    board_strs: impl IntoIterator<Item = &'a str>,
    board_muls: Option<&[i8]>,
) -> error::Returns<()> {
    let mut board = Vec::new();
    let alphabet_reader = alphabet::AlphabetReader::new_for_words(alphabet);
    let q_tile = alphabet_reader.next_tile(b"Q", 0).map(|x| x.0);
    let u_tile = alphabet_reader.next_tile(b"U", 0).map(|x| x.0);
    let mut ewf = EmbeddedWordsFinder::new(q_tile, u_tile);
    let mut ans_map = fash::MyHashMap::<bites::Bites, i32>::default();
    let mut ans = Vec::new();
    for board_str in board_strs {
        parse_embedded_words_board(&alphabet_reader, board_str, &mut board)?;
        let board_len = board.len();
        let effective_board_muls = match board_muls {
            Some(muls) if board_len == muls.len() => board_muls,
            _ => None,
        };
        let board_dim = isqrt(board_len);
        if board_dim * board_dim != board_len {
            wolges::return_error!(format!("{board_str} length {board_len} is not a square"));
        }
        let rows = board_dim;
        let cols = board_dim;
        writeln!(std::io::stdout(), "Board:")?;
        for r in 0..rows {
            write!(std::io::stdout(), "  ")?;
            for c in 0..cols {
                let tile = board[r * cols + c];
                write!(
                    std::io::stdout(),
                    "{}{}",
                    if tile == 0 {
                        "#"
                    } else {
                        alphabet.of_rack(tile).unwrap()
                    },
                    if matches!(q_tile, Some(q_tile) if q_tile == tile) {
                        'u'
                    } else {
                        ' '
                    }
                )?;
            }
            writeln!(std::io::stdout())?;
        }
        writeln!(std::io::stdout())?;
        ewf.resize(rows, cols);
        ans_map.clear();
        let t0 = std::time::Instant::now();
        ewf.find_embedded_words(&mut FindEmbeddedWordParams {
            board: &board,
            kwg,
            get_multiplier_at: &|idx| match effective_board_muls {
                Some(v) => v[idx],
                None => 1,
            },
            record_finding: &mut |word, mul| {
                let v = i32::from(mul)
                    * match word.len() {
                        3 => 1,
                        4 => 2,
                        5 => 4,
                        x if x >= 6 => 7 + (x - 6) * 4,
                        _ => 0,
                    } as i32;
                ans_map
                    .entry(word.into())
                    .and_modify(|e| {
                        if *e < v {
                            *e = v
                        }
                    })
                    .or_insert(v);
            },
        });
        writeln!(
            std::io::stdout(),
            "Found {} {} in {:?}",
            ans_map.len(),
            text::plural(&ans_map.len(), "word", "words"),
            t0.elapsed()
        )?;
        ans.clear();
        ans.extend(ans_map.drain());
        ans.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        let mut pt = 0;
        while pt < ans.len() {
            let cur_len = ans[pt].0.len();
            let pt2 = pt + ans[pt..].partition_point(|x| x.0.len() == cur_len);
            writeln!(
                std::io::stdout(),
                "{} {} of length {}:",
                pt2 - pt,
                text::plural(&(pt2 - pt), "word", "words"),
                cur_len
            )?;
            write!(std::io::stdout(), " ")?;
            for (word, score) in &ans[pt..pt2] {
                write!(std::io::stdout(), " ")?;
                for &tile in &word[..] {
                    write!(std::io::stdout(), "{}", alphabet.of_rack(tile).unwrap())?;
                }
                write!(std::io::stdout(), " ({score})")?;
            }
            writeln!(std::io::stdout())?;
            pt = pt2;
        }
        writeln!(std::io::stdout())?;
    }
    Ok(())
}

#[derive(clap::Parser)]
#[command(about = "find the words embedded in the built-in boards", version = wolges::VERSION)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(
        long,
        value_name = "NAME",
        default_value = "english",
        help = "bundled tiles, by their name"
    )]
    tiles: String,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "tiles",
        help = "a tiles file, as src/alphabets/*.txt, instead of bundled tiles"
    )]
    tiles_file: Option<String>,
    #[arg(long, help = "the word graphs are kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "the word graph")]
    kwg: String,
    #[arg(
        long,
        help = "the word graph of the boards made from the other word list"
    )]
    kwg2: String,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let alphabet = alphabet::make_alphabet_named_or_from_file(
        &cli.tiles,
        cli.tiles_file.as_deref().map(std::path::Path::new),
        &|path| Ok(std::fs::read_to_string(path)?),
    )?;
    Ok(find_words(&alphabet, &cli.kwg, &cli.kwg2, cli.kbwg)?)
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
    let kwg_path = wolges::error::ShellWord(kwg_path);
    Err(format!("{kwg_path} has tiles past these tiles' {alphabet_len}").into())
}

#[inline(always)]
fn find_words(
    alphabet: &alphabet::Alphabet,
    kwg_path: &str,
    kwg2_path: &str,
    kbwg: bool,
) -> error::Returns<()> {
    if false {
        let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read(kwg_path)?, kbwg)?;
        refuse_a_wider_graph(&kwg, alphabet, kwg_path)?;
        print_dawg(alphabet, &kwg)?;
        return Ok(());
    }
    let kwg = kwg::kbwg_from_bytes_alloc(std::fs::read(kwg_path)?, kbwg)?;
    refuse_a_wider_graph(&kwg, alphabet, kwg_path)?;
    if true {
        let nwl23_kwg = kwg::kbwg_from_bytes_alloc(std::fs::read(kwg2_path)?, kbwg)?;
        refuse_a_wider_graph(&nwl23_kwg, alphabet, kwg2_path)?;
        let known_boards = [
            &[
                1, 1, 1, 1, //
                1, 1, 1, 1, //
                1, 1, 1, 1, //
                1, 1, 1, 1, //
            ][..],
            &[
                0, 0, 2, 1, 0, 0, //
                0, 1, 1, 1, 1, 0, //
                1, 1, 1, 1, 1, 1, //
                1, 1, 1, 1, 1, 1, //
                0, 1, 1, 1, 1, 0, //
                0, 0, 1, 2, 0, 0, //
            ][..],
            &[
                3, 1, 1, 1, 0, 0, //
                1, 1, 1, 1, 0, 0, //
                1, 1, 1, 1, 1, 1, //
                1, 1, 1, 1, 1, 1, //
                0, 0, 1, 1, 1, 1, //
                0, 0, 1, 1, 1, 3, //
            ][..],
            &[
                2, 1, 1, 1, 1, 3, //
                1, 1, 1, 1, 1, 1, //
                1, 1, 0, 0, 1, 1, //
                1, 1, 0, 0, 1, 1, //
                1, 1, 1, 1, 1, 1, //
                3, 1, 1, 1, 1, 2, //
            ][..],
        ];
        test_find_embedded_words(
            alphabet,
            &nwl23_kwg, // actually nwl18
            ["LIASERTAPGADID##KEMA##IRAIVZQAEFEGSY"],
            Some(known_boards[3]),
        )?;
        test_find_embedded_words(alphabet, &nwl23_kwg, ["LIASERTAIDKEMAIR"], None)?; // actually twl14
        test_find_embedded_words(
            alphabet,
            &kwg,
            "
NQALBRYUDAMEWPAI
YELWRNOILEDAUMRRSOFOJEOAW
JAICOHDOOEGATBITETYREBRXALKNQURODNEE
WFRWFTOEYTAUELLDOANDLOMVTNIADEIDAONZ
MLEGTEBRWWAUIRFPODKXLIVIO
AFEEIUTSELRIANSAAUIEIVQDLOTCEFVEIIHN
ETARBAISAIHHOAEM
BNLWRQTTWEGIORUE
AAVOYREMSELEZLQIHEERICDICGWKWRNLEBPD
SPXYIERKBATDBJWR
AFSOGXNLESGTIRDD
SMIAGIDTGEREDNES
XNMTEAMGJCYPTDSUAVOLWARISQEOHUDIEFILRNRLEOWGECIODAHASGRIBNFETTRD
OEKOAUEJDIAQINBE
GOAEOURDOBALIEOH
TNXNOSDDDQIRAEIT
LWAURIHTSAALOITO
BSROBPDQUZATASOT
HIOUAIBAEUUIIOAE
ZCLONAUGEIRIINNE
IAGTENTARNAUNAER
CRIGIYSTVAEUEEPLLUIAOEDKLPJAOLEIAINEWRNUORNHOETRHEDGFAEIODAIUXEZ
RCNVFODIAYSNSTSY
RGIANBDYRMROCVQR
AEAREVWRSOEOOASR
LSEOBASRUAYEYEIO
POACNFETUIAERNLOOWORTNHIYUFCIGSDXVEALEGALDSHOISKURDGEELOAYMDEPMI
#CSRGGPUUETIDIN#
A#GHT#NLVFUAA#O#
IU#RO##ZDGAWO#II
VORU#ITOES#TOTEA
FEM#ISMEPNJRIEL#OVTYWEOEAWVEHNDSIZKGASIHT#OLOD#RGNCOC##ENL#AAPR#
TABCEEAWNREEOSRLLDGN####F#UN#OIAESTYNKACEPIHUEIST#AZRET#IDTYMUOE
        "
            .split_whitespace(),
            None,
        )?;
        return Ok(());
    }

    print_dawg(alphabet, &kwg)?;
    let t0 = std::time::Instant::now();
    let word_counts = kwg.count_words_alloc()?;
    writeln!(std::io::stdout(), "took {} ms", t0.elapsed().as_millis())?;
    writeln!(std::io::stdout(), "{:?}", &word_counts[0..100])?;
    let mut out_vec = Vec::new();
    let dawg_root = kwg.node(0)?.arc_index();
    // the indexes right-aligned, as wide as the last
    let width = format!("{}", word_counts[dawg_root as usize].saturating_sub(1)).len();
    for i in 0..word_counts[dawg_root as usize] {
        out_vec.clear();
        kwg.get_word_by_index(&word_counts, dawg_root, i, |v| {
            out_vec.push(v);
        })?;
        let j = kwg.get_word_index(&word_counts, dawg_root, &out_vec)?;
        writeln!(std::io::stdout(), "{i:width$} {j:width$} {out_vec:?}")?;
        assert_eq!(i, j);
    }
    assert_eq!(kwg.get_word_index(&word_counts, dawg_root, &[5, 3, 1])?, !0);
    assert_eq!(kwg.get_word_index(&word_counts, dawg_root, &[])?, !0);
    assert_eq!(kwg.get_word_index(&word_counts, dawg_root, &[1, 3])?, !0);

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
