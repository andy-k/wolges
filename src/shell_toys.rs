// Copyright (C) 2020-2026 Andy Kurnia.

// a toy test for each library only the shell uses through its public interface
// (shell-words, percent-encoding, and rustyline with its derive), on toy
// types, as library_toys does for the crate's

mod shell_words_toy {
    // split takes words as sh does: quotes of each kind, a backslash, a #
    // comment, spaces around; an open quote refused
    #[test]
    fn shell_words_splits_the_toy_lines() {
        let split = |line: &str| shell_words::split(line).unwrap();
        assert_eq!(
            split(r#"bonus -2 'a b' "c\"d" e\ f"#),
            ["bonus", "-2", "a b", "c\"d", "e f"]
        );
        assert_eq!(split("  a  "), ["a"]);
        assert_eq!(split("a #b"), ["a"]);
        assert_eq!(split("a#b"), ["a#b"]);
        assert_eq!(split("''"), [""]);
        assert!(split("").is_empty());
        let refused = shell_words::split("say 'open").err().unwrap();
        assert_eq!(refused.to_string(), "missing closing quote");
    }
}

mod percent_encoding_toy {
    // a part of a link decoded: each %XX its byte, the bytes as UTF-8, a %
    // without two hex digits kept, bytes not UTF-8 refused
    #[test]
    fn percent_encoding_decodes_the_toy_parts() {
        let decoded = |part: &str| {
            (percent_encoding::percent_decode_str(part).decode_utf8()).map(|text| text.into_owned())
        };
        assert_eq!(decoded("a%20b%2Fc%C3%A9").unwrap(), "a b/c\u{e9}");
        assert_eq!(decoded("100%").unwrap(), "100%");
        assert_eq!(decoded("%zz+").unwrap(), "%zz+");
        assert!(decoded("%FF").is_err());
    }
}

mod rustyline_toy {
    use rustyline::completion::{Candidate as _, Completer as _};
    use rustyline::highlight::Highlighter as _;
    use rustyline::hint::Hinter as _;
    use rustyline::history::History as _;
    use rustyline::validate::Validator as _;

    // a line editor's helper made of rustyline's own parts, as the shell's
    #[derive(rustyline_derive::Helper)]
    struct Toy {
        completer: rustyline::completion::FilenameCompleter,
        highlighter: rustyline::highlight::MatchingBracketHighlighter,
        validator: rustyline::validate::MatchingBracketValidator,
        hinter: rustyline::hint::HistoryHinter,
    }

    impl rustyline::completion::Completer for Toy {
        type Candidate = rustyline::completion::Pair;

        fn complete(
            &self,
            line: &str,
            pos: usize,
            ctx: &rustyline::Context<'_>,
        ) -> Result<(usize, Vec<rustyline::completion::Pair>), rustyline::error::ReadlineError>
        {
            self.completer.complete(line, pos, ctx)
        }
    }

    impl rustyline::hint::Hinter for Toy {
        type Hint = String;

        fn hint(&self, line: &str, pos: usize, ctx: &rustyline::Context<'_>) -> Option<String> {
            self.hinter.hint(line, pos, ctx)
        }
    }

    impl rustyline::highlight::Highlighter for Toy {
        fn highlight_prompt<'b, 's: 'b, 'p: 'b>(
            &'s self,
            prompt: &'p str,
            _default: bool,
        ) -> std::borrow::Cow<'b, str> {
            std::borrow::Cow::Borrowed(prompt)
        }

        fn highlight_hint<'h>(&self, hint: &'h str) -> std::borrow::Cow<'h, str> {
            std::borrow::Cow::Owned(format!("[{hint}]"))
        }

        fn highlight<'l>(&self, line: &'l str, pos: usize) -> std::borrow::Cow<'l, str> {
            self.highlighter.highlight(line, pos)
        }

        fn highlight_char(
            &self,
            line: &str,
            pos: usize,
            forced: rustyline::highlight::CmdKind,
        ) -> bool {
            self.highlighter.highlight_char(line, pos, forced)
        }
    }

    impl rustyline::validate::Validator for Toy {
        fn validate(
            &self,
            ctx: &mut rustyline::validate::ValidationContext<'_>,
        ) -> rustyline::Result<rustyline::validate::ValidationResult> {
            self.validator.validate(ctx)
        }

        fn validate_while_typing(&self) -> bool {
            self.validator.validate_while_typing()
        }
    }

    fn toy() -> Toy {
        Toy {
            completer: rustyline::completion::FilenameCompleter::new(),
            highlighter: rustyline::highlight::MatchingBracketHighlighter::new(),
            hinter: rustyline::hint::HistoryHinter {},
            validator: rustyline::validate::MatchingBracketValidator::new(),
        }
    }

    // every rustyline part the shell uses, with no terminal: the helper's
    // traits (each part's own answer through them), a history and its context,
    // a completion's pair, the editor made, given the helper, a key bound, and
    // a history entry; the errors a read ends with
    #[test]
    fn rustyline_parts_answer_the_toy_line() {
        let helper = toy();
        let mut history = rustyline::history::DefaultHistory::new();
        assert!(history.add("bonus 5").unwrap());
        let ctx = rustyline::Context::new(&history);
        assert_eq!(helper.hint("bon", 3, &ctx).as_deref(), Some("us 5"));
        assert_eq!(helper.hint("x", 1, &ctx), None);
        // files completed from the crate's directory, where tests run; a path
        // is split at the platform's separator
        let sep = std::path::MAIN_SEPARATOR;
        let line = format!("cat src{sep}shell_to");
        let (start, pairs) = helper.complete(&line, line.len(), &ctx).unwrap();
        let pairs = (pairs.iter())
            .map(|pair| (pair.display(), pair.replacement()))
            .collect::<Vec<_>>();
        let want = format!("src{sep}shell_toys.rs");
        assert_eq!((start, pairs), (4, vec![("shell_toys.rs", &want[..])]));
        let pair = rustyline::completion::Pair {
            display: "d".into(),
            replacement: "r".into(),
        };
        assert_eq!((pair.display(), pair.replacement()), ("d", "r"));
        // the bracket matching the one at the cursor
        assert!(helper.highlight_char("(a)", 0, rustyline::highlight::CmdKind::MoveCursor));
        assert_eq!(helper.highlight("(a)", 0), "(a\x1b[1;34m)\x1b[0m");
        assert_eq!(helper.highlight("a", 0), "a");
        assert_eq!(helper.highlight_hint("h"), "[h]");
        assert_eq!(helper.highlight_prompt(">> ", true), ">> ");
        assert!(!helper.validate_while_typing());

        let mut rl = rustyline::Editor::<Toy, rustyline::history::DefaultHistory>::new().unwrap();
        rl.set_helper(Some(toy()));
        assert!(rl.helper().is_some());
        let _ = rl.bind_sequence(rustyline::KeyEvent::ctrl('C'), rustyline::Cmd::Noop);
        assert!(rl.add_history_entry("bonus 5").unwrap());
        let ended: [rustyline::Result<String>; 2] = [
            Err(rustyline::error::ReadlineError::Interrupted),
            Err(rustyline::error::ReadlineError::Eof),
        ];
        assert!(ended.iter().all(|read| matches!(
            read,
            Err(rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof)
        )));
    }
}
