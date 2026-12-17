// Copyright (C) 2020-2026 Andy Kurnia.

// https://github.com/kkawakam/rustyline/blob/master/examples/example.rs

// a short form the shell takes, and the words it stands for
pub type ShortForm = (&'static str, &'static [&'static str]);

// the line editor's helper, its commands the shell's commands as the
// subcommands of that one
#[derive(rustyline_derive::Helper)]
pub struct MyHelper {
    completer: rustyline::completion::FilenameCompleter,
    highlighter: rustyline::highlight::MatchingBracketHighlighter,
    validator: rustyline::validate::MatchingBracketValidator,
    hinter: rustyline::hint::HistoryHinter,
    colored_prompt: String,
    commands: clap::Command,
    short_forms: &'static [ShortForm],
}

impl MyHelper {
    // the words Tab offers for the word up to pos, from where that word
    // starts: the commands' words, or the files the word could name, or both
    fn complete_at(
        &self,
        line: &str,
        pos: usize,
    ) -> Result<(usize, Vec<rustyline::completion::Pair>), rustyline::error::ReadlineError> {
        let Some((start, words, files)) = offer(&self.commands, self.short_forms, &line[..pos])
        else {
            return self.completer.complete_path(line, pos);
        };
        let mut pairs = (words.into_iter())
            .map(|word| rustyline::completion::Pair {
                display: word.clone(),
                replacement: word,
            })
            .collect::<Vec<_>>();
        if !files {
            return Ok((start, pairs));
        }
        // the file completer may start the word later (after an = or a <,
        // say), its files then offered as it offers them, or not with these
        // words
        let (from, mut paths) = self.completer.complete_path(line, pos)?;
        if pairs.is_empty() {
            return Ok((from, paths));
        }
        if from == start {
            pairs.append(&mut paths);
            pairs.sort_by(|a, b| a.display.cmp(&b.display));
            pairs.dedup_by(|a, b| a.display == b.display);
        }
        Ok((start, pairs))
    }
}

// whether word is a flag, not a value starting with - (a number below 0)
fn is_flag(word: &str) -> bool {
    word.len() > 1 && word.starts_with('-') && word.parse::<f64>().is_err()
}

// how many words arg takes at most, at a time it is named (or, for a
// positional, in all)
fn most_values(arg: &clap::Arg) -> usize {
    match arg.get_num_args() {
        Some(range) => range.max_values(),
        None if arg.is_positional() && matches!(arg.get_action(), clap::ArgAction::Append) => {
            usize::MAX
        }
        None => 1,
    }
}

// the values arg takes, when it names them
fn possible_values(arg: &clap::Arg) -> Vec<String> {
    (arg.get_value_parser()
        .possible_values()
        .into_iter()
        .flatten())
    .filter(|value| !value.is_hide_set())
    .map(|value| value.get_name().to_string())
    .collect()
}

// whether arg, hidden, is the --no-thing twin (or --thing) of a switch shown,
// as wolges::flags makes one
fn shown_twin(command: &clap::Command, arg: &clap::Arg) -> bool {
    let Some(long) = arg.get_long() else {
        return false;
    };
    let twin = match long.strip_prefix("no-") {
        Some(rest) => rest.to_string(),
        None => format!("no-{long}"),
    };
    (command.get_arguments()).any(|other| {
        !other.is_hide_set()
            && other.get_long() == Some(twin.as_str())
            && matches!(other.get_action(), clap::ArgAction::SetTrue)
    })
}

// whether arg names a file or a directory, as its definition says (else it is
// a move, a number, or the like, and Tab offers no file for it)
fn names_files(arg: &clap::Arg) -> bool {
    matches!(
        arg.get_value_hint(),
        clap::ValueHint::FilePath | clap::ValueHint::DirPath | clap::ValueHint::AnyPath
    )
}

// the names a command's subcommands are typed as
fn subcommand_names(command: &clap::Command) -> Vec<String> {
    (command.get_subcommands())
        .flat_map(|sub| std::iter::once(sub.get_name()).chain(sub.get_visible_aliases()))
        .map(String::from)
        .collect()
}

// the words Tab offers for the last word of before (the line up to the
// cursor), the shell's commands the subcommands of root: where that word
// starts, the words starting with it, and whether the files it could name are
// offered too; none for files alone in the file completer's way (a line run by
// sh, a word in quotes or escaped, or a command the shell does not know)
fn offer(
    root: &clap::Command,
    short_forms: &[ShortForm],
    before: &str,
) -> Option<(usize, Vec<String>, bool)> {
    if before.trim_start().starts_with('!') {
        return None;
    }
    let words = shell_words::split(before).ok()?;
    // a word typed next to the cursor joins the last word unless that one is
    // done
    let fresh = shell_words::split(&format!("{before}x")).ok()?.len() > words.len();
    let (done, typed) = match (fresh, words.split_last()) {
        (false, Some((typed, done))) => (done, typed.as_str()),
        _ => (&words[..], ""),
    };
    let start = before.len() - typed.len();
    if !before.ends_with(typed)
        || !before[..start]
            .chars()
            .last()
            .is_none_or(char::is_whitespace)
    {
        return None;
    }
    let starting = |offered: Vec<String>| {
        let mut offered = (offered.into_iter())
            .filter(|word| word.starts_with(typed))
            .collect::<Vec<_>>();
        offered.sort();
        offered.dedup();
        offered
    };
    // the commands' names, and the short forms
    let commands = || {
        let mut names = subcommand_names(root);
        names.extend(short_forms.iter().map(|(short, _)| short.to_string()));
        names
    };
    // timeout and its seconds run a command, its words read as that command's
    let mut done = done;
    while let [timeout, _, rest @ ..] = done
        && timeout == "timeout"
    {
        done = rest;
    }
    let Some(first) = done.first() else {
        // with no commands, the first word is a file
        root.get_subcommands().next()?;
        return Some((start, starting(commands()), false));
    };
    // the word after help names a command
    if first == "help" {
        return Some((start, starting(commands()), false));
    }
    // a short form's words written out in full
    let longer = (short_forms.iter()).find(|(short, _)| short == first);
    let done = match longer {
        Some((_, long)) => (long.iter().map(|word| word.to_string()))
            .chain(done[1..].iter().cloned())
            .collect(),
        None => done.to_vec(),
    };
    let mut command = root.find_subcommand(&done[0])?;
    // the flag the next word is a value of, and how many more it takes
    let mut taking: Option<(&clap::Arg, usize)> = None;
    // the positional the next word fills, and how many words it has
    let (mut positional, mut filled) = (0, 0);
    for word in &done[1..] {
        if let Some((arg, left)) = taking
            && !is_flag(word)
        {
            taking = (left > 1).then_some((arg, left - 1));
            continue;
        }
        taking = None;
        if let Some(long) = word.strip_prefix("--") {
            taking = (command.get_arguments())
                .find(|arg| arg.get_long() == Some(long))
                .filter(|arg| arg.get_action().takes_values())
                .map(|arg| (arg, most_values(arg)));
        } else if is_flag(word) {
            // a run of short flags, a value written right after the one that
            // takes it
            let shorts = word[1..].chars().collect::<Vec<_>>();
            for (i, short) in shorts.iter().enumerate() {
                let arg = (command.get_arguments()).find(|arg| arg.get_short() == Some(*short));
                if let Some(arg) = arg.filter(|arg| arg.get_action().takes_values()) {
                    if i + 1 == shorts.len() {
                        taking = Some((arg, most_values(arg)));
                    }
                    break;
                }
            }
        } else if let Some(sub) = command.find_subcommand(word) {
            command = sub;
            (positional, filled) = (0, 0);
        } else {
            filled += 1;
            let arg = command.get_positionals().nth(positional);
            if arg.is_some_and(|arg| filled >= most_values(arg)) {
                (positional, filled) = (positional + 1, 0);
            }
        }
    }
    if let Some((arg, _)) = taking
        && !is_flag(typed)
    {
        let values = possible_values(arg);
        let files = values.is_empty() && names_files(arg);
        return Some((start, starting(values), files));
    }
    if typed.starts_with('-') {
        let longs = (command.get_arguments())
            .filter(|arg| !arg.is_hide_set() || shown_twin(command, arg))
            .flat_map(|arg| {
                let aliases = arg.get_visible_aliases().unwrap_or_default();
                arg.get_long().into_iter().chain(aliases)
            })
            .map(|long| format!("--{long}"))
            .collect();
        return Some((start, starting(longs), false));
    }
    let mut names = subcommand_names(command);
    let arg = command.get_positionals().nth(positional);
    let values = arg.map(possible_values).unwrap_or_default();
    let files = values.is_empty() && arg.is_some_and(names_files);
    names.extend(values);
    Some((start, starting(names), files))
}

impl rustyline::completion::Completer for MyHelper {
    type Candidate = rustyline::completion::Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> Result<(usize, Vec<rustyline::completion::Pair>), rustyline::error::ReadlineError> {
        self.complete_at(line, pos)
    }
}

impl rustyline::hint::Hinter for MyHelper {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, ctx: &rustyline::Context<'_>) -> Option<String> {
        self.hinter.hint(line, pos, ctx)
    }
}

impl rustyline::highlight::Highlighter for MyHelper {
    #[inline(always)]
    fn highlight_prompt<'b, 's: 'b, 'p: 'b>(
        &'s self,
        prompt: &'p str,
        default: bool,
    ) -> std::borrow::Cow<'b, str> {
        if default {
            std::borrow::Cow::Borrowed(&self.colored_prompt)
        } else {
            std::borrow::Cow::Borrowed(prompt)
        }
    }

    #[inline(always)]
    fn highlight_hint<'h>(&self, hint: &'h str) -> std::borrow::Cow<'h, str> {
        std::borrow::Cow::Owned("\x1b[1m".to_owned() + hint + "\x1b[m")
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

impl rustyline::validate::Validator for MyHelper {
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

// a line editor whose Tab completes the subcommands of commands (and the short
// forms), their flags, and the values those take, else files
#[inline(always)]
pub fn new_rl_editor(
    commands: clap::Command,
    short_forms: &'static [ShortForm],
) -> Result<
    rustyline::Editor<MyHelper, rustyline::history::DefaultHistory>,
    rustyline::error::ReadlineError,
> {
    let mut rl = rustyline::Editor::new()?;
    rl.set_helper(Some(new_helper(commands, short_forms)));
    Ok(rl)
}

fn new_helper(commands: clap::Command, short_forms: &'static [ShortForm]) -> MyHelper {
    MyHelper {
        completer: rustyline::completion::FilenameCompleter::new(),
        highlighter: rustyline::highlight::MatchingBracketHighlighter::new(),
        hinter: rustyline::hint::HistoryHinter {},
        colored_prompt: ">> ".to_owned(),
        validator: rustyline::validate::MatchingBracketValidator::new(),
        commands,
        short_forms,
    }
}

#[cfg(test)]
mod tests {
    use super::{new_helper, offer};
    use crate::shell_session::commands::{SHORT_FORMS, completions};

    // what Tab offers at the end of line, the shell's commands its own
    fn offered(line: &str) -> Option<(usize, Vec<String>, bool)> {
        offer(&completions(), SHORT_FORMS, line)
    }

    fn words(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    // the first word is a command or a short form, so too after timeout and
    // its seconds and after help; an unknown command, a line run by sh, and a
    // word in quotes are files the file completer reads
    #[test]
    fn tab_completes_commands_and_short_forms() {
        let g = ["g", "gcg", "gen", "gl", "glu", "glw", "glx", "goto", "gs"];
        assert_eq!(offered("g"), Some((0, words(&g), false)));
        assert_eq!(
            offered("  en"),
            Some((2, words(&["end", "endgame"]), false))
        );
        assert_eq!(offered("pl"), Some((0, words(&["play", "player"]), false)));
        assert_eq!(offered("q"), Some((0, words(&["quote"]), false)));
        assert_eq!(
            offered("timeout 5 en"),
            Some((10, words(&["end", "endgame"]), false))
        );
        assert_eq!(
            offered("timeout 5 endgame --model "),
            Some((26, words(&["info-sets", "random-draws"]), false))
        );
        assert_eq!(
            offered("help en"),
            Some((5, words(&["end", "endgame"]), false))
        );
        assert_eq!(offered("cat x"), None);
        assert_eq!(offered("!ls g"), None);
        assert_eq!(offered("gcg load \"old fi"), None);
        assert_eq!(offered("gcg load old\\ fi"), None);
    }

    // a command's subcommands, flags (each switch's --no- twin too), and the
    // values they name; files only where a file goes, none where a move, a
    // number, or the like does
    #[test]
    fn tab_completes_subcommands_flags_and_values() {
        let none = |at: usize| Some((at, Vec::new(), false));
        let files = |at: usize| Some((at, Vec::new(), true));
        assert_eq!(
            offered("gcg "),
            Some((4, words(&["load", "save", "words"]), false))
        );
        assert_eq!(
            offered("gcg load -"),
            Some((9, words(&["--url", "--woogles", "--xt"]), false))
        );
        assert_eq!(
            offered("glw x --"),
            Some((6, words(&["--url", "--woogles", "--xt"]), false))
        );
        assert_eq!(offered("gs x --s"), Some((5, words(&["--shown"]), false)));
        assert_eq!(offered("l --no-"), Some((2, words(&["--no-sheet"]), false)));
        let twins = offered("endgame --no-").unwrap().1;
        for word in ["--no-cuts", "--no-estimates", "--no-withdraw"] {
            assert!(twins.iter().any(|twin| twin == word), "{twins:?}");
        }
        assert_eq!(
            offered("endgame --model "),
            Some((16, words(&["info-sets", "random-draws"]), false))
        );
        assert_eq!(
            offered("endgame --model i"),
            Some((16, words(&["info-sets"]), false))
        );
        for (line, values) in [
            ("nonstandard ", &["off", "on"][..]),
            ("progress o", &["off", "on"]),
            ("sim exact ", &["off", "on"]),
            ("infer passes ", &["off", "on"]),
            ("coordinates ", &["flipped", "standard"]),
            ("challenges bonus 5 ", &["turn", "word"]),
            ("infer p", &["passes", "public"]),
        ] {
            let at = line.rfind(' ').unwrap() + 1;
            assert_eq!(offered(line), Some((at, words(values), false)), "{line}");
        }
        // a move, a number, or an id: nothing
        assert_eq!(offered("endgame --model info-sets 8d"), none(26));
        assert_eq!(offered("p 8d "), none(5));
        assert_eq!(offered("goto "), none(5));
        assert_eq!(offered("gcg load --woogles "), none(19));
        assert_eq!(offered("glw "), none(4));
        assert_eq!(offered("sim add 8d at --bonus "), none(22));
        assert_eq!(offered("pwd "), none(4));
        assert_eq!(offered("pwd --"), none(4));
        // a file or a directory
        assert_eq!(offered("gcg load fi"), files(9));
        assert_eq!(offered("kwg "), files(4));
        assert_eq!(offered("cd "), files(3));
        assert_eq!(offered("gs x --shown "), none(13));
        assert_eq!(offered("gcg words out.txt a "), files(20));
    }

    // player N's kinds, a bot's pickers and settings, and preset's flags, as
    // their own definitions name them
    #[test]
    fn tab_completes_bots_and_presets() {
        let pickers = ["deft", "dynamic", "hasty", "simmer", "simmer-dynamic-root"];
        assert_eq!(
            offered("player 1 "),
            Some((9, words(&["bot", "given", "human"]), false))
        );
        assert_eq!(offered("player 2 bot "), Some((13, words(&pickers), false)));
        assert_eq!(
            offered("player 2 bot sim"),
            Some((13, words(&["simmer", "simmer-dynamic-root"]), false))
        );
        assert_eq!(offered("bot "), Some((4, words(&pickers), false)));
        assert_eq!(
            offered("bot deft --endgame "),
            Some((19, words(&["deft", "hasty", "solve"]), false))
        );
        assert_eq!(
            offered("bot --winp"),
            Some((4, words(&["--winpct"]), false))
        );
        assert_eq!(offered("bot --winpct "), Some((13, Vec::new(), true)));
        assert_eq!(offered("bot --iters "), Some((12, Vec::new(), false)));
        assert_eq!(
            offered("preset english --rack"),
            Some((15, words(&["--rack-size"]), false))
        );
        assert_eq!(
            offered("preset --tiles-file "),
            Some((20, Vec::new(), true))
        );
    }

    #[test]
    fn tab_takes_the_common_prefix_of_what_it_offers() {
        let helper = new_helper(completions(), SHORT_FORMS);
        let (start, pairs) = helper.complete_at("player 2 bot sim", 16).unwrap();
        let replacements = pairs
            .iter()
            .map(|pair| pair.replacement.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            (start, replacements),
            (13, vec!["simmer", "simmer-dynamic-root"])
        );
        // the cursor's word is the word Tab completes, whatever follows it
        let (start, pairs) = helper.complete_at("endgame --m info-sets", 11).unwrap();
        assert_eq!((start, pairs.len()), (8, 1));
        assert_eq!(pairs[0].replacement, "--model");
        // with no commands, Tab completes files as it did
        let files = new_helper(clap::Command::new("shell"), &[]);
        let here = env!("CARGO_MANIFEST_DIR");
        let line = format!("{here}/Cargo.to");
        let (start, pairs) = files.complete_at(&line, line.len()).unwrap();
        assert_eq!((start, pairs.len()), (0, 1));
        assert!(pairs[0].replacement.ends_with("/Cargo.toml"));
        // a file the file completer starts after an = is offered from there
        let line = format!("gcg load x={here}/Cargo.to");
        let (start, pairs) = helper.complete_at(&line, line.len()).unwrap();
        assert_eq!((start, pairs.len()), (11, 1));
        assert!(pairs[0].replacement.ends_with("/Cargo.toml"));
    }
}
