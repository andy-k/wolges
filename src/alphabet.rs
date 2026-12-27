// Copyright (C) 2020-2026 Andy Kurnia.

use super::{bites, bites_str, display, equity, error, text};

use std::str::FromStr;

#[derive(Clone)]
struct Tile {
    label: bites_str::BitesStr,
    blank_label: bites_str::BitesStr,
    freq: u8,
    score: i8,
    scaled_score: i32, // score * equity::SCALE, precomputed once
    is_vowel: bool,
    alias_labels: Vec<bites_str::BitesStr>,
    alias_blank_labels: Vec<bites_str::BitesStr>,
}

// how a tile of a game's own is written: shown, in a record (CGP, GCG, or
// SIU), and every way it is read
pub struct Spelled {
    pub tile: u8,
    pub held: u8, // the rack tile behind it
    pub shown: String,
    pub recorded: String,
    pub read: Vec<String>,
}

// a game's own spellings: the tiles of a rack, and each byte a board may hold
pub struct Spellings {
    pub racks: Vec<Spelled>,
    pub placed: Vec<Spelled>,
    pub signs: Vec<(String, String)>, // read, and what is written for each
}

struct OwnLabels {
    of: std::sync::Arc<Spellings>,
    placed: Box<[bites_str::BitesStr]>, // by the byte, empty for none
    recorded: Option<Alphabet>,         // as a record writes it, unless it is that
}

impl OwnLabels {
    #[cold]
    fn of_board(&self, idx: u8) -> Option<&str> {
        let label = &*self.placed[usize::from(idx)];
        (!label.is_empty()).then_some(label)
    }
}

#[derive(Clone)]
pub struct StaticAlphabet {
    own: Option<std::sync::Arc<OwnLabels>>,
    tiles: Vec<Tile>,
    widest_label_len: usize, // in codepoints for now (graphemes is too complex)
    num_tiles: u16,
    same_score_tile: Box<[u8]>,
    same_score_tile_bits: Box<[u64]>,
    tiles_by_descending_scores: Box<[u8]>,
    scores: [i8; 256], // by a tile's byte, a blank's (bit 7) the blank tile's
    scaled_scores: [i32; 256], // scores in equity's scale, by the same bytes
    vowels: u64,       // a bit for each tile
}

#[derive(Clone)]
pub enum Alphabet {
    Static(StaticAlphabet),
}

impl Alphabet {
    #[inline(always)]
    fn new_static(tiles: Vec<Tile>) -> Self {
        let num_letters = tiles.len() as u8;
        let mut same_score_tile = Box::from_iter(0..num_letters);
        let mut same_score_tile_bits = Vec::with_capacity(num_letters as usize);
        // sameness is defined only by same scores (is_vowel may mismatch).
        for i in 0..num_letters {
            if same_score_tile[i as usize] == i {
                let mut b = 1u64 << i;
                let v = tiles[i as usize].score;
                for j in i + 1..num_letters {
                    if tiles[j as usize].score == v {
                        same_score_tile[j as usize] = i;
                        b |= 1u64 << j;
                    }
                }
                same_score_tile_bits.push(b);
                if i == 0 && b != 1 {
                    // blank has same score as something else, use one of those.
                    // this keeps the gaddag builder working.
                    let v = (b & !1).trailing_zeros() as u8;
                    while b != 0 {
                        same_score_tile[b.trailing_zeros() as usize] = v;
                        b &= b - 1; // turn off lowest bit
                    }
                }
            } else {
                same_score_tile_bits
                    .push(same_score_tile_bits[same_score_tile[i as usize] as usize]);
            }
        }
        // each byte's score: a tile's own, a blank's (bit 7 set) the blank
        // tile's, and 0 past the alphabet
        let mut scores = [0i8; 256];
        let mut scaled_scores = [0i32; 256];
        let vowels = (tiles.iter().zip(0..)).fold(0u64, |bits, (tile, at)| {
            bits | u64::from(tile.is_vowel) << at
        });
        for byte in 0..256 {
            let tile = if byte & 0x80 != 0 { 0 } else { byte };
            if let Some(tile) = tiles.get(tile) {
                scores[byte] = tile.score;
                scaled_scores[byte] = tile.scaled_score;
            }
        }
        let mut tiles_by_descending_scores = Box::from_iter(0..num_letters);
        tiles_by_descending_scores.sort_unstable_by(|&a, &b| {
            tiles[b as usize]
                .score
                .cmp(&tiles[a as usize].score)
                .then(a.cmp(&b))
        });
        Self::Static(StaticAlphabet {
            own: None,
            widest_label_len: tiles.iter().fold(0, |acc, tile| {
                acc.max(tile.label.chars().count())
                    .max(tile.blank_label.chars().count())
            }),
            num_tiles: tiles.iter().map(|tile| u16::from(tile.freq)).sum(),
            same_score_tile,
            same_score_tile_bits: same_score_tile_bits.into_boxed_slice(),
            tiles_by_descending_scores,
            tiles,
            scores,
            scaled_scores,
            vowels,
        })
    }

    // runs once for each alphabet made, at startup: inlined, every maker would
    // carry its own copy of it
    #[inline(never)]
    pub fn new_static_from_text(s: &str) -> error::Returns<Self> {
        let mut tiles = Vec::new();
        for line_str in text::lines(s) {
            tiles.push(Self::tile_of_line(line_str).map_err(|e| format!("{line_str}: {e}"))?);
        }
        if !(1..=64).contains(&tiles.len()) {
            return Err("an alphabet has from 1 to 64 tiles".into());
        }
        Ok(Self::new_static(tiles))
    }

    // a line of a tiles file as a tile; its errors are said by the caller with
    // the line
    fn tile_of_line(line_str: &str) -> error::Returns<Tile> {
        let mut tokens = line_str.split_whitespace();
        // there is minimal error handling...
        let label: bites_str::BitesStr = tokens.next().ok_or("not enough tokens")?.into();
        let blank_label = tokens.next().ok_or("not enough tokens")?.into();
        let freq = u8::from_str(tokens.next().ok_or("not enough tokens")?)?;
        let score = i8::from_str(tokens.next().ok_or("not enough tokens")?)?;
        let is_vowel = match u8::from_str(tokens.next().ok_or("not enough tokens")?)? {
            0 => false,
            1 => true,
            _ => Err("invalid bool")?,
        };
        let num_alias_labels = usize::from_str(tokens.next().ok_or("not enough tokens")?)?;
        let mut alias_labels = Vec::new();
        for _ in 0..num_alias_labels {
            alias_labels.push(tokens.next().ok_or("not enough tokens")?.into());
        }
        let num_alias_blank_labels = usize::from_str(tokens.next().ok_or("not enough tokens")?)?;
        let mut alias_blank_labels = Vec::new();
        for _ in 0..num_alias_blank_labels {
            alias_blank_labels.push(tokens.next().ok_or("not enough tokens")?.into());
        }
        if tokens.next().is_some() {
            return Err("too many tokens".into());
        }
        Ok(Tile {
            label,
            blank_label,
            freq,
            scaled_score: i32::from(score) * equity::SCALE,
            score,
            is_vowel,
            alias_labels,
            alias_blank_labels,
        })
    }

    // the tiles of a tiles text, spelled as given
    pub fn new_static_spelled(s: &str, spellings: Spellings) -> error::Returns<Self> {
        let Self::Static(x) = Self::new_static_from_text(s)?;
        let of = std::sync::Arc::new(spellings);
        let recorded = Self::spelled(x.tiles.clone(), &of, true, None)?;
        Self::spelled(x.tiles, &of, false, Some(recorded))
    }

    fn spelled(
        mut tiles: Vec<Tile>,
        of: &std::sync::Arc<Spellings>,
        in_record: bool,
        recorded: Option<Self>,
    ) -> error::Returns<Self> {
        let label_of = |spelled: &Spelled| match in_record {
            true => bites_str::BitesStr::from(&*spelled.recorded),
            false => bites_str::BitesStr::from(&*spelled.shown),
        };
        if (of.racks.iter().chain(&of.placed))
            .any(|spelled| spelled.read.iter().any(String::is_empty))
        {
            return Err("a tile is read as no text".into());
        }
        for spelled in &of.racks {
            let tile = (tiles.get_mut(usize::from(spelled.tile))).ok_or("no such tile")?;
            tile.label = label_of(spelled);
        }
        let mut placed = Vec::new();
        placed.resize_with(1 << u8::BITS, || bites_str::BitesStr::from(""));
        for spelled in &of.placed {
            placed[usize::from(spelled.tile)] = label_of(spelled);
            tiles.get(usize::from(spelled.held)).ok_or("no such tile")?;
        }
        for (tile, byte) in tiles.iter_mut().zip(0u8..) {
            tile.blank_label
                .clone_from(&placed[usize::from(byte | 0x80)]);
        }
        let Self::Static(mut made) = Self::new_static(tiles);
        for spelled in &of.placed {
            let (byte, held) = (usize::from(spelled.tile), usize::from(spelled.held));
            made.scores[byte] = made.scores[held];
            made.scaled_scores[byte] = made.scaled_scores[held];
        }
        made.own = Some(std::sync::Arc::new(OwnLabels {
            of: std::sync::Arc::clone(of),
            placed: placed.into_boxed_slice(),
            recorded,
        }));
        Ok(Self::Static(made))
    }

    // the same tiles as a record of a game writes them
    #[inline]
    pub fn recorded(&self) -> &Self {
        let Self::Static(x) = self;
        (x.own.as_ref())
            .and_then(|own| own.recorded.as_ref())
            .unwrap_or(self)
    }

    #[inline]
    fn spellings(&self) -> Option<&Spellings> {
        let Self::Static(x) = self;
        x.own.as_ref().map(|own| &*own.of)
    }

    // whether a tile is read as it is typed, neither its case nor a / or a ?
    // before it saying that it is a blank
    pub(crate) fn reads_as_typed(&self) -> bool {
        let Self::Static(x) = self;
        x.own.is_some()
    }

    // text typed, each sign that is only read as it is written
    pub fn as_written<'t>(&self, typed: &'t str) -> std::borrow::Cow<'t, str> {
        let Self::Static(x) = self;
        let mut text = std::borrow::Cow::Borrowed(typed);
        for (sign, written) in x.own.iter().flat_map(|own| &own.of.signs) {
            if text.contains(&**sign) {
                text = text.replace(&**sign, written).into();
            }
        }
        text
    }

    // the same tiles, each label of more than one letter in brackets
    pub(crate) fn bracketed(&self) -> Self {
        if self.reads_as_typed() {
            return self.recorded().clone();
        }
        let Self::Static(x) = self;
        let mut tiles = x.tiles.clone();
        for tile in &mut tiles {
            for label in [&mut tile.label, &mut tile.blank_label] {
                if label.chars().count() > 1 && !label.starts_with('[') {
                    *label = (&format!("[{}]", &**label)[..]).into();
                }
            }
        }
        Self::new_static(tiles)
    }

    // whether these are as many of the same tiles, at the same scores
    pub(crate) fn is_as(&self, other: &Self) -> bool {
        let (Self::Static(x), Self::Static(y)) = (self, other);
        let same = |a: &Tile, b: &Tile| {
            (&*a.label, &*a.blank_label) == (&*b.label, &*b.blank_label)
                && (a.freq, a.score) == (b.freq, b.score)
        };
        x.tiles.len() == y.tiles.len() && x.tiles.iter().zip(&y.tiles).all(|(a, b)| same(a, b))
    }

    #[inline(always)]
    pub fn len(&self) -> u8 {
        match self {
            Alphabet::Static(x) => x.tiles.len() as u8,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    fn get(&self, idx: u8) -> &Tile {
        match self {
            Alphabet::Static(x) => &x.tiles[idx as usize],
        }
    }

    #[inline(always)]
    pub fn widest_label_len(&self) -> usize {
        match self {
            Alphabet::Static(x) => x.widest_label_len,
        }
    }

    // how wide a square of this board is written
    pub fn widest_on(&self, board_tiles: &[u8]) -> usize {
        let Self::Static(x) = self;
        match &x.own {
            None => x.widest_label_len,
            Some(own) => (board_tiles.iter())
                .map(|&tile| own.placed[usize::from(tile)].chars().count())
                .fold(1, usize::max),
        }
    }

    #[inline(always)]
    pub fn num_tiles(&self) -> u16 {
        match self {
            Alphabet::Static(x) => x.num_tiles,
        }
    }

    #[inline(always)]
    pub fn of_board(&self, idx: u8) -> Option<&str> {
        let Self::Static(x) = self;
        if let Some(own) = &x.own {
            return own.of_board(idx);
        }
        let c = idx & 0x7f;
        if c == 0 || c >= self.len() {
            None
        } else if idx & 0x80 == 0 {
            Some(&self.get(c).label)
        } else {
            Some(&self.get(c).blank_label)
        }
    }

    // whether of_board has a label
    #[inline(always)]
    pub fn is_of_board(&self, idx: u8) -> bool {
        let Self::Static(x) = self;
        match &x.own {
            Some(own) => own.of_board(idx).is_some(),
            None => (1..self.len()).contains(&(idx & 0x7f)),
        }
    }

    #[inline(always)]
    pub fn of_rack(&self, idx: u8) -> Option<&str> {
        if idx >= self.len() {
            None
        } else {
            Some(&self.get(idx).label)
        }
    }

    #[inline(always)]
    pub fn score(&self, idx: u8) -> i8 {
        debug_assert!(idx & 0x80 != 0 || idx < self.len() || self.reads_as_typed());
        match self {
            Alphabet::Static(x) => x.scores[idx as usize],
        }
    }

    #[inline(always)]
    pub fn scaled_score(&self, idx: u8) -> equity::Equity {
        debug_assert!(idx & 0x80 != 0 || idx < self.len() || self.reads_as_typed());
        match self {
            Alphabet::Static(x) => equity::Equity::new(x.scaled_scores[idx as usize]),
        }
    }

    #[inline(always)]
    pub fn is_vowel(&self, idx: u8) -> bool {
        match self {
            Alphabet::Static(x) => x.vowels >> (idx & 0x3f) & 1 != 0,
        }
    }

    #[inline(always)]
    pub fn freq(&self, idx: u8) -> u8 {
        self.get(idx).freq
    }

    #[inline(always)]
    pub fn representative_same_score_tile(&self, idx: u8) -> u8 {
        match self {
            Alphabet::Static(x) => {
                if idx >= self.len() {
                    idx
                } else {
                    x.same_score_tile[idx as usize]
                }
            }
        }
    }

    #[inline(always)]
    pub fn same_score_tile_bits(&self, idx: u8) -> u64 {
        match self {
            Alphabet::Static(x) => {
                if idx >= self.len() {
                    0
                } else {
                    x.same_score_tile_bits[idx as usize]
                }
            }
        }
    }

    #[inline(always)]
    pub fn tiles_by_descending_scores(&self) -> &[u8] {
        match self {
            Alphabet::Static(x) => &x.tiles_by_descending_scores[..],
        }
    }

    #[inline(always)]
    pub fn fmt_rack<'a>(&'a self, rack: &'a [u8]) -> WriteableRack<'a> {
        WriteableRack {
            alphabet: self,
            rack,
        }
    }

    #[inline(always)]
    pub fn rack_score(&self, rack: &[u8]) -> equity::Points {
        equity::Points::new(rack.iter().map(|&t| i32::from(self.score(t))).sum::<i32>())
    }

    #[inline(always)]
    pub fn scaled_rack_score(&self, rack: &[u8]) -> equity::Equity {
        equity::Equity::new(
            rack.iter()
                .map(|&t| self.scaled_score(t).raw())
                .sum::<i32>(),
        )
    }
}

pub struct WriteableRack<'a> {
    alphabet: &'a Alphabet,
    rack: &'a [u8],
}

impl std::fmt::Display for WriteableRack<'_> {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return display::pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl WriteableRack<'_> {
    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        // a rack written - is an empty one
        if let &[tile] = self.rack
            && self.alphabet.of_rack(tile) == Some("-")
        {
            return f.write_str("[-]");
        }
        for &tile in self.rack {
            write!(f, "{}", self.alphabet.of_rack(tile).unwrap())?;
        }
        Ok(())
    }
}

// each make_*_alphabet below runs once for each game config made with it, at
// startup, so none is worth a copy in each of its callers
macro_rules! new_static_alphabet_from_file {
    ($filename: expr) => {
        Alphabet::new_static_from_text(include_str!($filename)).unwrap()
    };
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Catalan
// with QU tile instead of Q
#[inline(never)]
pub fn make_catalan_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/catalan.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Catalan
// note: Ç and L·L have different scores from regular.
#[inline(never)]
pub fn make_super_catalan_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/super_catalan.txt")
}

// for pass-through kwg reading/building, cannot be used for games.
#[inline(never)]
pub fn make_decimal_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/decimal.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Dutch
#[inline(never)]
pub fn make_dutch_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/dutch.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#English
#[inline(never)]
pub fn make_english_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/english.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#French
// https://en.wikipedia.org/wiki/French_orthography
#[inline(never)]
pub fn make_french_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/french.txt")
}

// for pass-through kwg reading/building, cannot be used for games.
#[inline(never)]
pub fn make_hex_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/hex.txt")
}

// https://web.archive.org/web/20220207074935/http://hkcrosswordclub.com/?cat=14
#[inline(never)]
pub fn make_hong_kong_english_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/hong_kong_english.txt")
}

// https://en.wikipedia.org/wiki/Super_Scrabble
#[inline(never)]
pub fn make_super_english_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/super_english.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#German
#[inline(never)]
pub fn make_german_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/german.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#German
// the 200-tile Super Scrabble set.
#[inline(never)]
pub fn make_super_german_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/super_german.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Italian
// J K W X Y are not letters of the standard Italian alphabet: they have no
// tiles, and a blank stands for one in a borrowed word
#[inline(never)]
pub fn make_italian_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/italian.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Norwegian
// https://en.wikipedia.org/wiki/Norwegian_orthography
// https://unicode.org/mail-arch/unicode-ml/y2002-m01/0297.html
// also this ordering matches system locale files
#[inline(never)]
pub fn make_norwegian_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/norwegian.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Polish
// https://en.wikipedia.org/wiki/Polish_alphabet#Letters
// https://en.wikipedia.org/wiki/Polish_phonology#Vowels
#[inline(never)]
pub fn make_polish_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/polish.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Slovenian
#[inline(never)]
pub fn make_slovene_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/slovene.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Spanish
// based on Spanish-language sets sold outside North America
// (CH/LL/RR are ambiguous and should not be supported)
#[inline(never)]
pub fn make_spanish_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/spanish.txt")
}

// https://en.wikipedia.org/wiki/Scrabble_letter_distributions#Swedish
// https://en.wikipedia.org/wiki/Swedish_alphabet
// https://en.wikipedia.org/wiki/Swedish_phonology#Vowels
// Å Ä Ö are distinct letters sorted after Z; Ü collates after Y ("German y"),
// Æ as Ä, Ø as Ö (Unicode CLDR sv: &Y<<ü, &z<å<ä<<æ<ö<<ø).
// also this ordering matches system locale files.
#[inline(never)]
pub fn make_swedish_alphabet() -> Alphabet {
    new_static_alphabet_from_file!("alphabets/swedish.txt")
}

pub type MakeAlphabet = fn() -> Alphabet;

pub const ALPHABETS: &[(&str, MakeAlphabet)] = &[
    ("catalan", make_catalan_alphabet),
    ("decimal", make_decimal_alphabet),
    ("dutch", make_dutch_alphabet),
    ("english", make_english_alphabet),
    ("french", make_french_alphabet),
    ("german", make_german_alphabet),
    ("hex", make_hex_alphabet),
    ("hong-kong-english", make_hong_kong_english_alphabet),
    ("italian", make_italian_alphabet),
    ("norwegian", make_norwegian_alphabet),
    ("polish", make_polish_alphabet),
    ("slovene", make_slovene_alphabet),
    ("spanish", make_spanish_alphabet),
    ("super-catalan", make_super_catalan_alphabet),
    ("super-english", make_super_english_alphabet),
    ("super-german", make_super_german_alphabet),
    ("swedish", make_swedish_alphabet),
];

#[inline]
pub fn make_alphabet_by_name(name: &str) -> Option<Alphabet> {
    ALPHABETS
        .iter()
        .find(|(this_name, _)| *this_name == name)
        .map(|(_, make)| make())
}

// bundled tiles by their name, never read as a file.
#[inline]
pub fn make_alphabet_named(name: &str) -> error::Returns<Alphabet> {
    make_alphabet_by_name(name).ok_or_else(|| {
        error::new(format!(
            "{name} is not bundled tiles ({})",
            ALPHABETS
                .iter()
                .map(|&(name, _)| name)
                .collect::<Vec<_>>()
                .join(", "),
            name = error::Quoted(&name)
        ))
        .into()
    })
}

// the alphabet of the text read_file returns for path, never taken as the name
// of bundled tiles.
#[inline]
pub fn make_alphabet_from_file(
    path: &std::path::Path,
    read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
) -> error::Returns<Alphabet> {
    let text = read_file(path).map_err(|e| {
        error::new(format!(
            "{} is not a readable file: {e}",
            error::ShellWord(path)
        ))
    })?;
    Ok(Alphabet::new_static_from_text(&text)
        .map_err(|e| error::new(format!("{}: {e}", error::ShellWord(path))))?)
}

// the tiles a program's --tiles and --tiles-file give: the file, if given,
// else the bundled tiles of the name.
#[inline]
pub fn make_alphabet_named_or_from_file(
    name: &str,
    file: Option<&std::path::Path>,
    read_file: &impl Fn(&std::path::Path) -> error::Returns<String>,
) -> error::Returns<Alphabet> {
    match file {
        Some(file) => make_alphabet_from_file(file, read_file),
        None => make_alphabet_named(name),
    }
}

pub struct AlphabetReader {
    supported_tiles: Box<[(u8, bites::Bites)]>,
    by_first_byte: [Option<(usize, usize)>; 256],
}

// This is slow, but supports multi-codepoint tiles with greedy matching.
impl AlphabetReader {
    #[inline(always)]
    pub fn new_for_tiles(mut supported_tiles: Box<[(u8, bites::Bites)]>) -> Self {
        // sort supported tiles by first byte (asc), length (desc), and tile (asc).
        supported_tiles.sort_unstable_by(|(a_tile, a_label), (b_tile, b_label)| {
            a_label[0].cmp(&b_label[0]).then_with(|| {
                b_label
                    .len()
                    .cmp(&a_label.len())
                    .then_with(|| a_tile.cmp(b_tile))
            })
        });
        let mut h = [None; 256];
        let mut i = supported_tiles.len();
        while i > 0 {
            i -= 1;
            let (_tile, label) = &supported_tiles[i];
            let label0 = label[0];
            let mut j = i;
            while j > 0 && supported_tiles[j - 1].1[0] == label0 {
                j -= 1;
            }
            h[label0 as usize] = Some((j, i + 1));
            i = j;
        }
        Self {
            supported_tiles,
            by_first_byte: h,
        }
    }

    // every way these are read
    #[cold]
    fn new_for_spelled(spelled: &[Spelled]) -> Self {
        let mut tiles = Vec::new();
        for spelled in spelled {
            for text in &spelled.read {
                tiles.push((spelled.tile, text.as_bytes().into()));
            }
        }
        Self::new_for_tiles(tiles.into_boxed_slice())
    }

    // Recognizes [A-Z] and [a-z] identically, as well as aliases.
    #[inline(always)]
    pub fn new_for_words(alphabet: &Alphabet) -> Self {
        if let Some(own) = alphabet.spellings() {
            return Self::new_for_spelled(&own.placed);
        }
        let alphabet_len = alphabet.len();
        let mut cap = 0;
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            cap += 2 + tile.alias_labels.len() + tile.alias_blank_labels.len();
        }
        let mut supported_tiles = Vec::with_capacity(cap);
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            supported_tiles.push((idx, tile.label.as_bytes().into()));
            for alias in tile.alias_labels.iter() {
                supported_tiles.push((idx, alias.as_bytes().into()));
            }
            supported_tiles.push((idx, tile.blank_label.as_bytes().into()));
            for alias in tile.alias_blank_labels.iter() {
                supported_tiles.push((idx, alias.as_bytes().into()));
            }
        }
        let supported_tiles = supported_tiles.into_boxed_slice();
        Self::new_for_tiles(supported_tiles)
    }

    // Same as new_for_words but merge tiles with same score.
    #[inline(always)]
    pub fn new_for_word_scores(alphabet: &Alphabet) -> Self {
        let alphabet_len = alphabet.len();
        let mut cap = 0;
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            cap += 2 + tile.alias_labels.len() + tile.alias_blank_labels.len();
        }
        let mut supported_tiles = Vec::with_capacity(cap);
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            let representative_idx = alphabet.representative_same_score_tile(idx);
            supported_tiles.push((representative_idx, tile.label.as_bytes().into()));
            for alias in tile.alias_labels.iter() {
                supported_tiles.push((representative_idx, alias.as_bytes().into()));
            }
            supported_tiles.push((representative_idx, tile.blank_label.as_bytes().into()));
            for alias in tile.alias_blank_labels.iter() {
                supported_tiles.push((representative_idx, alias.as_bytes().into()));
            }
        }
        let supported_tiles = supported_tiles.into_boxed_slice();
        Self::new_for_tiles(supported_tiles)
    }

    // Recognizes [?A-Z] and [a-z] identically, as well as aliases.
    // A label that begins with a blank's is a blank and what follows.
    #[inline(always)]
    pub fn new_for_racks(alphabet: &Alphabet) -> Self {
        if let Some(own) = alphabet.spellings() {
            return Self::new_for_spelled(&own.racks);
        }
        let alphabet_len = alphabet.len();
        let mut cap = 0;
        if alphabet_len > 0 {
            let tile = alphabet.get(0);
            cap += 1 + tile.alias_labels.len();
        }
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            cap += 2 + tile.alias_labels.len() + tile.alias_blank_labels.len();
        }
        let mut supported_tiles = Vec::with_capacity(cap);
        if alphabet_len > 0 {
            let tile = alphabet.get(0);
            supported_tiles.push((0, tile.label.as_bytes().into()));
            for alias in tile.alias_labels.iter() {
                supported_tiles.push((0, alias.as_bytes().into()));
            }
        }
        let begins_with_blank = |label: &str| {
            let blank = alphabet.get(0);
            std::iter::once(&blank.label)
                .chain(&blank.alias_labels)
                .any(|blank| label.starts_with(&**blank))
        };
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            supported_tiles.push((idx, tile.label.as_bytes().into()));
            for alias in tile.alias_labels.iter() {
                supported_tiles.push((idx, alias.as_bytes().into()));
            }
            for label in std::iter::once(&tile.blank_label).chain(&tile.alias_blank_labels) {
                if !begins_with_blank(label) {
                    supported_tiles.push((idx, label.as_bytes().into()));
                }
            }
        }
        let supported_tiles = supported_tiles.into_boxed_slice();
        Self::new_for_tiles(supported_tiles)
    }

    // Recognizes [A-Za-z] and aliases. Play-through needs to be dealt with separately.
    #[inline(always)]
    pub fn new_for_plays(alphabet: &Alphabet) -> Self {
        if let Some(own) = alphabet.spellings() {
            return Self::new_for_spelled(&own.placed);
        }
        let alphabet_len = alphabet.len();
        let mut cap = 0;
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            cap += 2 + tile.alias_labels.len() + tile.alias_blank_labels.len();
        }
        let mut supported_tiles = Vec::with_capacity(cap);
        for idx in 1..alphabet_len {
            let tile = alphabet.get(idx);
            supported_tiles.push((idx, tile.label.as_bytes().into()));
            for alias in tile.alias_labels.iter() {
                supported_tiles.push((idx, alias.as_bytes().into()));
            }
            let blank_idx = idx | 0x80;
            supported_tiles.push((blank_idx, tile.blank_label.as_bytes().into()));
            for alias in tile.alias_blank_labels.iter() {
                supported_tiles.push((blank_idx, alias.as_bytes().into()));
            }
        }
        let supported_tiles = supported_tiles.into_boxed_slice();
        Self::new_for_tiles(supported_tiles)
    }

    // Given sb (str.as_bytes()) and ix, decode the next tile starting at
    // sb[ix]. Returns Some((tile, updated_index)) if it is a valid tile.
    // Returns None if it is not a valid tile, or if ix >= sb.len().
    #[inline(always)]
    pub fn next_tile(&self, sb: &[u8], ix: usize) -> Option<(u8, usize)> {
        // by_first_byte has a slot for every byte, each the range of
        // supported_tiles whose labels start with that byte
        let (range_lo, range_hi) = self.by_first_byte[*sb.get(ix)? as usize]?;
        let rest = &sb[ix + 1..];
        for (tile, label) in &self.supported_tiles[range_lo..range_hi] {
            if rest.starts_with(&label[1..]) {
                return Some((*tile, ix + label.len()));
            }
        }
        None
    }

    #[inline(always)]
    pub fn set_word(&self, s: &str, v: &mut Vec<u8>) -> error::Returns<()> {
        v.clear();
        self.append_word(s, v)
    }

    #[inline(always)]
    pub fn append_word(&self, s: &str, v: &mut Vec<u8>) -> error::Returns<()> {
        if !s.is_empty() {
            v.reserve(s.len());
            let sb = s.as_bytes();
            let mut ix = 0;
            while ix < sb.len() {
                if let Some((tile, end_ix)) = self.next_tile(sb, ix) {
                    v.push(tile);
                    ix = end_ix;
                } else {
                    crate::return_error!(format!(
                        "invalid tile after {} in {s}",
                        error::Quoted(&s[..ix]),
                        s = error::Quoted(&s)
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[inline]
    fn tiles_text(num_tiles: usize, score: i8) -> String {
        let mut text = String::from("?\t?\t2\t0\t0\t0\t0\n");
        for i in 1..num_tiles {
            text.push_str(&format!("T{i}\tt{i}\t1\t{score}\t0\t0\t0\n"));
        }
        text
    }

    // the english tiles, but the E a dash, which a record writes in brackets
    pub fn dashed() -> Alphabet {
        let text = include_str!("alphabets/english.txt").replace('E', "-");
        let plain = make_english_alphabet();
        let dash = 5;
        let spelled = |tile: u8| {
            let label = match tile == dash {
                true => "-",
                false => plain.of_rack(tile).unwrap(),
            };
            let bracketed = format!("[{label}]");
            Spelled {
                tile,
                held: tile,
                shown: label.into(),
                recorded: match tile == dash {
                    true => bracketed.clone(),
                    false => label.into(),
                },
                read: vec![label.into(), bracketed],
            }
        };
        let placed = (1..plain.len()).flat_map(|tile| {
            let face = spelled(tile);
            let blank = Spelled {
                tile: tile | 0x80,
                held: 0,
                shown: format!("?{}", face.shown),
                recorded: format!("?{}", face.recorded),
                read: face.read.iter().map(|read| format!("?{read}")).collect(),
            };
            [face, blank]
        });
        let spellings = Spellings {
            racks: (0..plain.len()).map(spelled).collect(),
            placed: placed.collect(),
            signs: vec![("\u{2212}".into(), "-".into())],
        };
        Alphabet::new_static_spelled(&text, spellings).unwrap()
    }

    #[test]
    #[inline]
    fn an_alphabets_own_spellings_are_written_and_read() {
        let alphabet = dashed();
        let dash = 5;
        assert_eq!(alphabet.of_board(dash | 0x80), Some("?-"));
        assert_eq!(alphabet.recorded().of_board(dash | 0x80), Some("?[-]"));
        assert_eq!(alphabet.score(dash | 0x80), alphabet.score(0));
        assert_eq!(alphabet.as_written("A\u{2212}"), "A-");
        let mut tiles = Vec::new();
        let plays = AlphabetReader::new_for_plays(&alphabet);
        plays.set_word("?-[-]A?[A]", &mut tiles).unwrap();
        assert_eq!(tiles, [dash | 0x80, dash, 1, 0x81]);
        for shown in [&alphabet, alphabet.recorded()] {
            let racks = AlphabetReader::new_for_racks(shown);
            let text = shown.fmt_rack(&[0, dash, 1]).to_string();
            racks.set_word(&text, &mut tiles).unwrap();
            assert_eq!(tiles, [0, dash, 1], "{text}");
        }
    }

    #[test]
    #[inline]
    fn a_rack_reads_a_blank_before_what_follows_it() {
        let text = "? ? 2 0 0 0 0\n0 ?0 3 1 0 0 1 !0\n+ ?+ 3 1 0 1 p 1 ?p\n";
        let alphabet = Alphabet::new_static_from_text(text).unwrap();
        let mut tiles = Vec::new();
        let racks = AlphabetReader::new_for_racks(&alphabet);
        racks.set_word("?0?+?p!0", &mut tiles).unwrap();
        assert_eq!(tiles, [0, 1, 0, 2, 0, 2, 1]);
        let plays = AlphabetReader::new_for_plays(&alphabet);
        plays.set_word("?0?+?p", &mut tiles).unwrap();
        assert_eq!(tiles, [0x81, 0x82, 0x82]);
    }

    #[test]
    #[inline]
    fn a_tile_file_reads_the_same_whatever_its_line_endings() {
        let text = tiles_text(27, 1);
        let tiles = |alphabet: &Alphabet| {
            (0..alphabet.len())
                .map(|t| {
                    (
                        alphabet.of_board(t).map(String::from),
                        alphabet.of_rack(t).map(String::from),
                        alphabet.freq(t),
                        alphabet.score(t),
                        alphabet.is_vowel(t),
                    )
                })
                .collect::<Vec<_>>()
        };
        let want = tiles(&Alphabet::new_static_from_text(&text).unwrap());
        for ending in ["\r\n", "\r"] {
            let read = Alphabet::new_static_from_text(&text.replace('\n', ending)).unwrap();
            assert_eq!(tiles(&read), want, "{ending:?}");
        }
    }

    #[test]
    #[inline]
    fn a_tile_file_takes_any_score_and_up_to_64_tiles() {
        assert!(Alphabet::new_static_from_text(&tiles_text(27, 32)).is_ok());
        assert!(Alphabet::new_static_from_text(&tiles_text(27, -32)).is_ok());
        let alphabet = Alphabet::new_static_from_text(&tiles_text(27, 127)).unwrap();
        assert_eq!(alphabet.scaled_score(1).raw(), 127 * equity::SCALE);
        assert!(Alphabet::new_static_from_text(&tiles_text(27, -128)).is_ok());
        assert!(Alphabet::new_static_from_text(&tiles_text(64, 1)).is_ok());
        assert!(Alphabet::new_static_from_text(&tiles_text(65, 1)).is_err());
        assert!(Alphabet::new_static_from_text("").is_err());
    }

    #[test]
    #[inline]
    fn every_bundled_alphabet_is_found_by_its_name() {
        for (i, (name, make)) in ALPHABETS.iter().enumerate() {
            assert!(
                i == 0 || ALPHABETS[i - 1].0 < *name,
                "{name} is out of order"
            );
            let alphabet = make_alphabet_by_name(name).unwrap();
            assert_eq!(alphabet.len(), make().len(), "{name}");
            assert_eq!(alphabet.num_tiles(), make().num_tiles(), "{name}");
        }
        assert!(make_alphabet_by_name("klingon").is_none());
    }

    // the Italian set: 120 tiles, two of them blanks, and all 26 letters, of
    // which J K W X Y have no tiles yet read in a word as any letter does
    #[test]
    #[inline]
    fn the_italian_set_has_no_j_k_w_x_y_tiles() {
        let alphabet = make_italian_alphabet();
        assert_eq!(
            (alphabet.len(), alphabet.num_tiles(), alphabet.freq(0)),
            (27, 120, 2)
        );
        let mut word = Vec::new();
        AlphabetReader::new_for_words(&alphabet)
            .set_word("JKWXY", &mut word)
            .unwrap();
        assert_eq!(word.len(), 5);
        assert!(word.iter().all(|&tile| alphabet.freq(tile) == 0));
        let without = (1..alphabet.len())
            .filter(|&tile| alphabet.freq(tile) == 0)
            .count();
        assert_eq!(without, 5);
    }

    #[test]
    #[inline]
    fn a_name_is_bundled_tiles_and_a_file_is_read() {
        let read_file = |path: &std::path::Path| -> error::Returns<String> {
            match path.to_str().unwrap_or_default() {
                "few.txt" => Ok(tiles_text(5, 3)),
                "dear.txt" => Ok("?\t?\t2\t0\t0\t0\t0\nA\ta\t1\t128\t0\t0\t0\n".to_string()),
                _ => Err(format!("no file {}", error::ShellWord(path)).into()),
            }
        };
        let english = make_alphabet_named("english").unwrap();
        assert_eq!(english.len(), make_english_alphabet().len());
        assert_eq!(
            make_alphabet_from_file(std::path::Path::new("few.txt"), &read_file)
                .unwrap()
                .len(),
            5
        );
        let unnamed = make_alphabet_named("few.txt").err().unwrap().to_string();
        assert!(
            unnamed.starts_with("\"few.txt\" is not bundled tiles"),
            "{unnamed}"
        );
        let unread = (make_alphabet_from_file(std::path::Path::new("english"), &read_file))
            .err()
            .unwrap()
            .to_string();
        assert!(
            unread.starts_with("\"english\" is not a readable file"),
            "{unread}"
        );
        let unparsed = (make_alphabet_from_file(std::path::Path::new("dear.txt"), &read_file))
            .err()
            .unwrap()
            .to_string();
        assert!(unparsed.starts_with("\"dear.txt\": "), "{unparsed}");
    }
}
