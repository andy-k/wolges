// Copyright (C) 2020-2027 Andy Kurnia.

// lines joined into commands as sh joins them: a line whose quote is open, or
// that ends with a backslash neither quoted nor escaped, goes on with the next

use crate::{shell_session, text};

// a command's line, or several, a newline between them (shell_words keeps one
// in a quote, and takes away one after a backslash)
pub struct Line {
    pub text: String,
    pub number: usize,       // its first line's, from 1
    pub open: Option<usize>, // the line its quote left open began on
}

pub struct Joiner {
    line: Option<Line>,   // the command not ended yet
    before: &'static str, // what the next line is read after: that quote, or a
    // letter for a word a backslash broke
    count: usize, // of the lines read
}

// what the line after text is read after, if text goes on with it
fn goes_on(text: &str) -> Option<&'static str> {
    let Ok(words) = shell_words::split(text) else {
        return Some(match shell_words::split(&[text, "'"].concat()) {
            Ok(_) => "'",
            Err(_) => "\"",
        });
    };
    if !text.ends_with('\\') {
        return None;
    }
    // in a comment, or after another backslash, it joins nothing
    let joined = shell_words::split(&[text, "\n"].concat()).ok()?;
    (joined != words).then_some(match joined.len() == words.len() {
        true => "x",
        false => "",
    })
}

// whether the quote text starts with ends in it
fn closes(text: &str, quote: &'static str) -> bool {
    (text.match_indices(quote).skip(1)).any(|(at, _)| shell_words::split(&text[..=at]).is_ok())
}

impl Joiner {
    pub fn new() -> Self {
        Self {
            line: None,
            before: "",
            count: 0,
        }
    }

    // the command that ends with this line, if one does
    pub fn push(&mut self, line: &str) -> Option<Line> {
        self.count += 1;
        let mut joined = match self.line.take() {
            Some(mut joined) => {
                joined.text.push('\n');
                joined.text.push_str(line);
                joined
            }
            None => {
                self.before = "";
                let joined = Line {
                    text: line.to_string(),
                    number: self.count,
                    open: None,
                };
                // quote takes its line as typed; so does cmd.exe, to which a
                // ' is no quote
                if shell_session::quote_text(line).is_some()
                    || cfg!(windows) && line.trim_start().starts_with('!')
                {
                    return Some(joined);
                }
                joined
            }
        };
        let read = [self.before, line].concat();
        let Some(before) = goes_on(&read) else {
            joined.open = None;
            return Some(joined);
        };
        joined.open = match (before, joined.open) {
            ("'" | "\"", Some(at)) if before == self.before && !closes(&read, before) => Some(at),
            ("'" | "\"", _) => Some(self.count),
            _ => None,
        };
        self.before = before;
        self.line = Some(joined);
        None
    }

    // the command the input ends in, its quote open or its last line's
    // backslash taken away with the newline after it
    pub fn finish(&mut self) -> Option<Line> {
        let mut line = self.line.take()?;
        if line.open.is_none() {
            line.text.push('\n');
        }
        Some(line)
    }
}

// the lines of what is typed or pasted, an empty last one too
pub fn typed(text: &str) -> impl Iterator<Item = &str> {
    let last = (text.is_empty() || text.ends_with(['\n', '\r'])).then_some("");
    text::lines(text).chain(last)
}

// the commands of a text
pub fn commands(text: &str) -> Vec<Line> {
    let mut joiner = Joiner::new();
    let mut commands = (text::lines(text))
        .filter_map(|line| joiner.push(line))
        .collect::<Vec<_>>();
    commands.extend(joiner.finish());
    commands
}

// what is said of a quote still open at the end, from the line it began on
pub fn unclosed(at: usize) -> String {
    format!(
        "Bad quoting: {}, opened on line {at}",
        shell_words::ParseError
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Vec<(usize, Vec<String>)> {
        (commands(text).into_iter())
            .map(|line| (line.number, shell_words::split(&line.text).unwrap()))
            .collect()
    }

    // each text's commands, and the lines they start on, as bash 5.3 runs them
    #[test]
    #[inline]
    fn lines_join_as_bash_joins_them() {
        for (text, want) in [
            (
                "a 'b\nc' d\ne\n",
                &[(1, &["a", "b\nc", "d"][..]), (3, &["e"])][..],
            ),
            ("a \"b\nc\" d", &[(1, &["a", "b\nc", "d"])]),
            ("a b\\\nc d\ne", &[(1, &["a", "bc", "d"]), (3, &["e"])]),
            ("a \"b\\\nc\"", &[(1, &["a", "bc"])]),
            ("a 'b\\\nc'", &[(1, &["a", "b\\\nc"])]),
            ("a \"b\\\"\nc\"", &[(1, &["a", "b\"\nc"])]),
            ("a b\\\\\nc", &[(1, &["a", "b\\"]), (2, &["c"])]),
            ("a \\\n#b\nc", &[(1, &["a"]), (3, &["c"])]),
            ("a b\\\n#c", &[(1, &["a", "b#c"])]),
            ("a # it's\nb", &[(1, &["a"]), (2, &["b"])]),
            ("a # b\\\nc", &[(1, &["a"]), (2, &["c"])]),
            ("a 'b\n\n c'", &[(1, &["a", "b\n\n c"])]),
            (
                "a 'b\nc' 'd\ne'\nf",
                &[(1, &["a", "b\nc", "d\ne"]), (4, &["f"])],
            ),
            ("a 'b\r\nc'\r\nd", &[(1, &["a", "b\nc"]), (3, &["d"])]),
            ("a b\\\n", &[(1, &["a", "b"])]),
        ] {
            let read = read(text);
            let read = (read.iter())
                .map(|(number, words)| (*number, words.iter().map(String::as_str).collect()))
                .collect::<Vec<(usize, Vec<_>)>>();
            let want = (want.iter())
                .map(|&(number, words)| (number, words.to_vec()))
                .collect::<Vec<_>>();
            assert_eq!(read, want, "{text:?}");
        }
    }

    // a quote open at the end is named by the line it began on, not by the
    // command's first; the commands before it are read
    #[test]
    #[inline]
    fn a_quote_left_open_is_named_by_its_line() {
        for (text, number, at) in [
            ("a\nb 'c\nd\n", 2, 2),
            ("a\nb 'c\nd' 'e\nf\n", 2, 3),
            ("a\nb \"c\n\\\"d'\nf\n", 2, 2),
            ("a\nb 'c\nd' \"e\nf\n", 2, 3),
            ("a\nb \\\n'c\nf", 2, 3),
        ] {
            let commands = commands(text);
            let open = (commands.iter()).map(|line| (line.number, line.open));
            assert_eq!(
                open.collect::<Vec<_>>(),
                [(1, None), (number, Some(at))],
                "{text:?}"
            );
            assert!(shell_words::split(&commands[1].text).is_err());
        }
        assert_eq!(
            unclosed(3),
            "Bad quoting: missing closing quote, opened on line 3"
        );
    }

    #[test]
    #[inline]
    fn a_line_of_quote_goes_on_with_no_other() {
        let commands = commands("quote it's\nquote a\\\nb");
        assert_eq!(commands.len(), 3);
    }
}
