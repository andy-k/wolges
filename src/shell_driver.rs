// Copyright (C) 2020-2026 Andy Kurnia.

// the shell's line driver: the files sourced, the lines typed, what a line
// waits for, and the commands that run a line, kept apart from the line
// editor that reads the lines

use crate::game_kind::{Arms, GameKind, Words};
use crate::{endgame, error, rlhelper, shell_lines, shell_session, text};
use rustyline::ExternalPrinter as _;
use shell_session::commands::{Command, Killed};
use std::io::{IsTerminal as _, Write};

// what a line waits for before the lines after it run: a job's end, the end of
// every job, a time, or the end of a job fg brought forward (which Ctrl+C
// stops)
pub enum Waiting {
    Job(usize),
    Fg(usize),
    Jobs,
    Until(std::time::Instant),
}

// a file source runs, a job of its own: its number, its name, its commands
// left (the last first, each with the file it is of), how many it has, how
// many have run, and what its line runs waits for
pub struct File {
    pub number: usize,
    pub name: String,
    pub lines: Vec<(shell_lines::Line, String)>,
    pub total: usize,
    pub done: usize,
    pub waiting: Option<Waiting>,
}

// what the shell keeps between lines: the files sourced (the first runs, the
// others wait in line), the lines typed not yet run, what a line typed waits
// for (wait, sleep), whether the prompt shows, whether lines are typed at a
// terminal, and whether the last command typed was an exit that asked first
pub struct Shell {
    pub files: std::collections::VecDeque<File>,
    pub typed: std::collections::VecDeque<String>,
    pub waiting: Option<Waiting>,
    pub reading: bool,
    pub sourcing: shell_session::Flag,
    pub terminal: bool,
    pub asked: bool,
}

impl Shell {
    // the next line of the file that runs, unless what its last line runs is
    // still to be waited for
    pub fn next_file_line<K: GameKind, const LEAN: bool>(
        &mut self,
        session: &shell_session::Session<K, LEAN>,
    ) -> Option<(shell_lines::Line, String)>
    where
        endgame::Arm<LEAN>: Arms<K::Moves>,
    {
        loop {
            let file = self.files.front_mut()?;
            if file.waiting.as_ref().is_some_and(|w| waited(w, session)) {
                file.waiting = None;
            }
            if file.waiting.is_some() {
                return None;
            }
            if let Some(line) = file.lines.pop() {
                file.done += 1;
                return Some(line);
            }
            self.files.pop_front();
        }
    }

    // the soonest time a line waits for, or a job is to be stopped
    pub fn next_time<K: GameKind, const LEAN: bool>(
        &self,
        session: &shell_session::Session<K, LEAN>,
    ) -> Option<std::time::Instant>
    where
        endgame::Arm<LEAN>: Arms<K::Moves>,
    {
        let until = |waiting: &Option<Waiting>| match waiting {
            Some(Waiting::Until(until)) => Some(*until),
            _ => None,
        };
        let files = self.files.front().and_then(|file| until(&file.waiting));
        [until(&self.waiting), files, session.next_deadline()]
            .into_iter()
            .flatten()
            .min()
    }

    // Ctrl+C: a wait, a sleep, or an fg typed ends (the job fg brought forward
    // stopped); else the file that runs stops, and the job its line runs, the
    // files waiting in line left to run
    pub fn interrupted<K: GameKind, const LEAN: bool>(
        &mut self,
        session: &mut shell_session::Session<K, LEAN>,
    ) -> error::Returns<()>
    where
        endgame::Arm<LEAN>: Arms<K::Moves>,
    {
        if let Some(waiting) = self.waiting.take() {
            // the job fg brought forward stops, its work kept, as pause stops
            // it
            if let Waiting::Fg(n) = waiting
                && session.has_job(n)
            {
                session.stop_job(n)?;
            }
            return Ok(());
        }
        if let Some(file) = self.files.pop_front() {
            if let Some(Waiting::Job(n)) = file.waiting
                && session.has_job(n)
            {
                session.kill_job(n)?;
            }
            writeln!(
                session.out(),
                "{}: stopped by Ctrl+C, the lines after it not run",
                file.name
            )?;
        }
        Ok(())
    }
}

// whether what a line waits for has come
pub fn waited<K: GameKind, const LEAN: bool>(
    waiting: &Waiting,
    session: &shell_session::Session<K, LEAN>,
) -> bool
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    match waiting {
        Waiting::Job(n) | Waiting::Fg(n) => !session.job_running(*n),
        Waiting::Jobs => !session.any_running(),
        Waiting::Until(until) => std::time::Instant::now() >= *until,
    }
}

// a line run, typed or from the file that runs: a line of a file runs to its
// end before the next unless it ends with &; a line typed at a terminal leaves
// the job it starts in the background. False to leave the shell
pub fn run_line<K: GameKind, const LEAN: bool>(
    shell: &mut Shell,
    session: &mut shell_session::Session<K, LEAN>,
    line: &str,
    typed: bool,
) -> error::Returns<bool>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // an exit that asked first leaves at the next command only if that is an
    // exit too
    let asked = std::mem::take(&mut shell.asked);
    // a line of ! goes to the user's shell whole, & and quotes and all, and is
    // never logged
    if let Some(command) = line.trim_start().strip_prefix('!') {
        match bang(command.trim()) {
            Ok(status) if !status.success() => writeln!(session.out(), "{status}")?,
            Ok(_) => {}
            Err(err) => writeln!(session.out(), "error: {err}")?,
        }
        return Ok(true);
    }
    // a line of quote prints the rest of it as typed, & and quotes and all, as
    // one word the line splitting reads back whole
    if let Some(text) = shell_session::quote_text(line) {
        match text {
            "" => writeln!(session.out(), "error: quote TEXT")?,
            text => writeln!(session.out(), "{}", crate::error::ShellWord(text))?,
        }
        return Ok(true);
    }
    let (line, in_background) = match in_background(line) {
        Some(line) => (line, true),
        None => (line, false),
    };
    let strings = match shell_words::split(line) {
        Ok(strings) => strings,
        Err(err) => {
            writeln!(session.out(), "Bad quoting: {err}")?;
            return Ok(true);
        }
    };
    if strings.is_empty() {
        shell.asked = asked;
        return Ok(true);
    }
    // a job a line of a file started is waited for, unless the line ends with
    // &
    let wait_for = |shell: &mut Shell, n: usize| {
        if let (false, false, Some(file)) = (typed, in_background, shell.files.front_mut()) {
            file.waiting = Some(Waiting::Job(n));
        }
    };
    let ran = (|| -> error::Returns<bool> {
        // the line read as its command, once: clap's help for it shown as
        // asked, and a line that is no command refused
        let Some((logged, command)) = session.read(line, &strings, typed)? else {
            return Ok(true);
        };
        match &command {
            Command::Shell(shell_session::commands::ShellCommand::Help { words }) => {
                let size = shell_session::TERMINAL_SIZE.load(std::sync::atomic::Ordering::Relaxed);
                let word = (!words.is_empty()).then(|| words.join(" "));
                let width = usize::try_from(size >> 32).unwrap_or(0);
                // help alone says first what holds for every command
                if word.is_none() {
                    let twins = crate::flags::TWINS_HELP.replace("SWITCH", "cuts");
                    write_wrapped(&mut session.out(), &twins, width)?;
                    writeln!(session.out())?;
                }
                write_help(
                    &mut session.out(),
                    &shell_session::help_rows::<K>(),
                    word.as_deref(),
                    width,
                )?;
            }
            // typed at a terminal, it asks before leaving moves not saved;
            // from a file or a pipe it leaves as it is told
            Command::Shell(shell_session::commands::ShellCommand::Exit)
                if typed && shell.terminal && !asked && session.unsaved() =>
            {
                writeln!(
                    session.out(),
                    "the game has changes not saved; exit again to leave"
                )?;
                shell.asked = true;
            }
            Command::Shell(shell_session::commands::ShellCommand::Exit) => return Ok(false),
            Command::Shell(shell_session::commands::ShellCommand::Size) => {
                let size = shell_session::TERMINAL_SIZE.load(std::sync::atomic::Ordering::Relaxed);
                let mut out = session.out();
                match (size >> 32, size & u64::from(u32::MAX)) {
                    (0, _) | (_, 0) => writeln!(out, "not a terminal")?,
                    (columns, rows) => writeln!(
                        out,
                        "{columns} {}, {rows} {}",
                        text::plural(&columns, "column", "columns"),
                        text::plural(&rows, "row", "rows")
                    )?,
                }
            }
            Command::Shell(shell_session::commands::ShellCommand::Source { file: path }) => {
                let name = error::ShellWord(path).to_string();
                // the error names the file it could not read
                let text = std::fs::read_to_string(path).map_err(|err| format!("{name}: {err}"))?;
                let mut lines = (shell_lines::commands(&text).into_iter())
                    .map(|line| (line, name.clone()))
                    .collect::<Vec<_>>();
                lines.reverse();
                let total = lines.len();
                match (typed, shell.files.front_mut()) {
                    // a file a file sources runs there, its lines in place
                    (false, Some(file)) => {
                        file.lines.append(&mut lines);
                        file.total += total;
                    }
                    _ => {
                        let number = session.take_job_number();
                        if !shell.files.is_empty() {
                            writeln!(session.out(), "job {number} waits for the files before it")?;
                        }
                        shell.files.push_back(File {
                            number,
                            name: name.clone(),
                            lines,
                            total,
                            done: 0,
                            waiting: None,
                        });
                    }
                }
            }
            Command::Job(shell_session::commands::JobCommand::Ps) => {
                let mut rows = session.job_rows()?;
                for (at, file) in shell.files.iter().enumerate() {
                    let state = if at == 0 { "running" } else { "waiting" };
                    rows.push((
                        file.number,
                        format!(
                            "{:>3}  source   {}  {state}  line {} of {}",
                            file.number, file.name, file.done, file.total
                        ),
                    ));
                }
                rows.sort_unstable_by_key(|(n, _)| *n);
                let mut out = session.out();
                for (_, row) in rows {
                    writeln!(out, "{row}")?;
                }
            }
            Command::Job(shell_session::commands::JobCommand::Kill { n: Killed::Done }) => {
                session.kill_done_jobs()?
            }
            Command::Job(shell_session::commands::JobCommand::Kill { n: Killed::Job(n) }) => {
                let n = *n;
                match shell.files.iter().position(|file| file.number == n) {
                    Some(at) => {
                        if let Some(file) = shell.files.remove(at)
                            && let Some(Waiting::Job(job)) = file.waiting
                            && session.has_job(job)
                        {
                            session.kill_job(job)?;
                        }
                    }
                    None => session.kill_job(n)?,
                }
            }
            // as a terminal's shell brings a job to the foreground: the
            // current job, and the lines after wait for its end, Ctrl+C
            // stopping it
            Command::Job(shell_session::commands::JobCommand::Fg { n }) => {
                let n = *n;
                session.fg_job(n)?;
                if session.job_running(n) {
                    match (typed, shell.files.front_mut()) {
                        (false, Some(file)) => file.waiting = Some(Waiting::Job(n)),
                        _ => shell.waiting = Some(Waiting::Fg(n)),
                    }
                }
            }
            Command::Job(shell_session::commands::JobCommand::Bg) => {
                let file = shell.files.front_mut();
                let job = file.and_then(|file| match file.waiting.take() {
                    Some(Waiting::Job(n)) => Some(n),
                    waiting => {
                        file.waiting = waiting;
                        None
                    }
                });
                let n = job.ok_or("no line of a file runs to send to the background")?;
                writeln!(session.out(), "job {n} runs in the background")?;
            }
            Command::Job(shell_session::commands::JobCommand::Wait { n }) => {
                let waiting = match *n {
                    None => Waiting::Jobs,
                    Some(n) => {
                        if !session.has_job(n) && !shell.files.iter().any(|file| file.number == n) {
                            return Err(format!("no job {n}").into());
                        }
                        Waiting::Job(n)
                    }
                };
                match (typed, shell.files.front_mut()) {
                    (false, Some(file)) => file.waiting = Some(waiting),
                    _ => shell.waiting = Some(waiting),
                }
            }
            Command::Job(shell_session::commands::JobCommand::Sleep { seconds }) => {
                let seconds = shell_session::seconds_of(*seconds).map_err(|_| "sleep SECONDS")?;
                let until = Waiting::Until(std::time::Instant::now() + seconds);
                match (typed, shell.files.front_mut()) {
                    (false, Some(file)) => file.waiting = Some(until),
                    _ => shell.waiting = Some(until),
                }
            }
            Command::Job(shell_session::commands::JobCommand::Timeout { seconds, command }) => {
                let after =
                    shell_session::seconds_of(*seconds).map_err(|_| "timeout SECONDS COMMAND")?;
                // the command's line as typed (quote prints it so), else its
                // words quoted again, so that the line logged splits back into
                // them
                let line = (typed_rest(line, 2, command))
                    .map_or_else(|| shell_session::line_of(command), String::from);
                let Some((line, command)) = session.read(&line, command, typed)? else {
                    return Ok(true);
                };
                // a command that runs here, not as a job (any command with no
                // terminal), is stopped once the time has passed, as Ctrl+C
                // stops it
                let stop = session.pause();
                let (ended, timer) = std::sync::mpsc::channel::<()>();
                let stops = stop.clone();
                let watch = std::thread::Builder::new().spawn(move || {
                    if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                        timer.recv_timeout(after)
                    {
                        shell_session::raise(&stops);
                    }
                })?;
                let started = session.run(&line, &command, typed);
                drop(ended);
                watch.join().map_err(|_| "timeout's clock failed")?;
                stop.store(false, std::sync::atomic::Ordering::SeqCst);
                if let Some(n) = started? {
                    if session.job_running(n) {
                        session.job_deadline(n, after)?;
                    }
                    wait_for(shell, n);
                }
            }
            _ => {
                let started = match in_background {
                    true => session.run_in_background(&logged, &command, typed)?,
                    false => session.run(&logged, &command, typed)?,
                };
                if let Some(n) = started {
                    wait_for(shell, n);
                }
            }
        }
        Ok(true)
    })();
    match ran {
        Ok(went_on) => Ok(went_on),
        Err(err) => {
            writeln!(session.out(), "error: {err}")?;
            Ok(true)
        }
    }
}

// a command of the file that runs, after it is shown with its place; one whose
// quote is still open where the file ends is not run
fn run_file_line<K: GameKind, const LEAN: bool>(
    shell: &mut Shell,
    session: &mut shell_session::Session<K, LEAN>,
    line: &shell_lines::Line,
    name: &str,
) -> error::Returns<bool>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    let number = line.number;
    if let Some(at) = line.open {
        let first = text::lines(&line.text).next().unwrap_or_default();
        writeln!(session.out(), "{name}:{number}> {first}")?;
        writeln!(session.out(), "{}", shell_lines::unclosed(at))?;
        return Ok(true);
    }
    writeln!(session.out(), "{name}:{number}> {}", line.text)?;
    shell
        .sourcing
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let went_on = run_line(shell, session, &line.text, false);
    shell
        .sourcing
        .store(false, std::sync::atomic::Ordering::SeqCst);
    went_on
}

// the rows of help, each section's heading and a colon, then its rows, each
// the command, two spaces, and what it does, those naming word only (in
// either, case ignored) when it is given, a heading only over a row shown, a
// blank line before each heading and row but the first and a heading's first:
// each row wrapped at its spaces to width columns, its later lines indented
// two, a word longer than a line on a line of its own; unwrapped where the
// width is zero (not a terminal)
pub fn write_help<'h>(
    out: &mut impl Write,
    sections: &[(&str, impl AsRef<[(&'h str, &'h str)]>)],
    word: Option<&str>,
    width: usize,
) -> error::Returns<()> {
    let lower = word.map(str::to_lowercase);
    let mut found = false;
    for (heading, commands) in sections {
        let mut headed = false;
        for (command, what) in commands.as_ref() {
            let what = shell_session::help_text(what);
            if let Some(lower) = &lower
                && !command.to_lowercase().contains(lower)
                && !what.to_lowercase().contains(lower)
            {
                continue;
            }
            if found {
                writeln!(out)?;
            }
            if !headed {
                writeln!(out, "{heading}:")?;
                headed = true;
            }
            found = true;
            write_wrapped(out, &format!("{command}  {what}"), width)?;
        }
    }
    if let (Some(word), false) = (word, found) {
        writeln!(out, "no command names {word}")?;
    }
    Ok(())
}

// a line of help wrapped at its spaces to width columns, its later lines
// indented two, a word longer than a line on a line of its own; unwrapped
// where the width is zero (not a terminal)
pub fn write_wrapped(out: &mut impl Write, row: &str, width: usize) -> error::Returns<()> {
    if width == 0 {
        writeln!(out, "{row}")?;
        return Ok(());
    }
    // the columns the line holds so far, whether the row has no word yet, and
    // the spaces before the next word
    let (mut used, mut bare, mut spaces) = (0, true, 0);
    for piece in row.split(' ') {
        if piece.is_empty() {
            spaces += 1;
            continue;
        }
        let length = piece.chars().count();
        if bare {
            write!(out, "{piece}")?;
            used += length;
        } else if used + spaces + 1 + length <= width {
            write!(out, "{:spaces$} {piece}", "")?;
            used += spaces + 1 + length;
        } else {
            write!(out, "\n  {piece}")?;
            used = 2 + length;
        }
        (bare, spaces) = (false, 0);
    }
    writeln!(out)?;
    Ok(())
}

// the rest of a line after its first skip words, as typed, if it splits into
// words (none where the words skipped are quoted, say)
pub fn typed_rest<'a>(line: &'a str, skip: usize, words: &[String]) -> Option<&'a str> {
    let mut rest = line.trim_start();
    for _ in 0..skip {
        if rest.is_empty() {
            return None;
        }
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        rest = rest[end..].trim_start();
    }
    (shell_words::split(rest).ok()? == words).then_some(rest)
}

// a line that sh would run in the background, less its &: one ending with an &
// that is neither quoted nor escaped, a space before it or not, so that the
// line less it splits into the same words, the last of them shorter by the &
// or the & a word of its own, and some command before it. An & quoted ('a&' or
// "a&"), escaped (a\&), or in a comment is part of the line as sh reads it,
// and runs nothing in the background; && at the end, or an & with nothing
// before it, is no line sh runs at all (a syntax error), and none here either
pub fn in_background(line: &str) -> Option<&str> {
    let before = line.trim_end().strip_suffix('&')?;
    let (Ok(words), Ok(shorter)) = (shell_words::split(line), shell_words::split(before)) else {
        return None;
    };
    let (last, rest) = words.split_last()?;
    let ended = if last == "&" {
        rest == shorter
    } else {
        last.strip_suffix('&')
            .is_some_and(|word| shorter.split_last() == Some((&word.to_string(), rest)))
    };
    // not && (before itself ending so), and some command before the &
    (ended && !shorter.is_empty() && in_background(before).is_none()).then_some(before)
}

// run a line of ! (the command after it, empty for a bare !) through the
// user's shell, SHELL (or /bin/sh) with -c, or on Windows COMSPEC (or cmd.exe)
// with /C, a bare ! starting that shell itself, with the shell's input and
// output, till it exits: its exit status, from a line typed or one of a file
pub fn bang(command: &str) -> error::Returns<std::process::ExitStatus> {
    let (variable, fallback) = if cfg!(windows) {
        ("COMSPEC", "cmd.exe")
    } else {
        ("SHELL", "/bin/sh")
    };
    let shell = std::env::var_os(variable)
        .filter(|shell| !shell.is_empty())
        .unwrap_or_else(|| fallback.into());
    let mut run = std::process::Command::new(&shell);
    if !command.is_empty() {
        #[cfg(windows)]
        {
            // cmd.exe takes the line after /C as it is, unquoted
            use std::os::windows::process::CommandExt;
            run.arg("/C").raw_arg(command);
        }
        #[cfg(not(windows))]
        run.arg("-c").arg(command);
    }
    // what was said before goes out before what the command says
    std::io::stdout().flush()?;
    let status = run
        .status()
        .map_err(|err| format!("{}: {err}", error::ShellWord(&shell)))?;
    Ok(status)
}

// what Ctrl+C does (main's handler): while a line typed runs here (typing), it
// raises pause, which stops the command as the pause command would, and that
// is all; while a file's line runs here (sourcing), it raises pause too; and
// then it says so to the shell, which stops a wait or a sleep typed, else the
// file that runs
pub fn ctrl_c(
    typing: &std::sync::atomic::AtomicBool,
    sourcing: &std::sync::atomic::AtomicBool,
    pause: &std::sync::atomic::AtomicBool,
    events: &std::sync::mpsc::Sender<shell_session::Event>,
) {
    if typing.load(std::sync::atomic::Ordering::SeqCst) {
        shell_session::raise(pause);
        return;
    }
    if sourcing.load(std::sync::atomic::Ordering::SeqCst) {
        shell_session::raise(pause);
    }
    // with the shell gone, no one is there to hear it
    events.send(shell_session::Event::Interrupt).ok();
}

// what a program's options say of its shell: whether it prints no progress,
// the memory it keeps within, the threads it runs on, the rules, and the tiles
// and the board that these are made of
pub struct ShellOptions {
    pub quiet: bool,
    pub memory: Option<endgame::MemoryLimit>,
    pub threads: Option<i64>,
    pub rules: crate::game_config::GameConfig,
    pub parts: shell_session::PresetParts,
    // flipped coordinates, and whether that was said over the preset's
    pub coordinates: (bool, bool),
}

// the shell of words, compiled here with what the library shares
pub fn run_words_shell(options: ShellOptions) -> error::Returns<()> {
    run_shell::<Words, false>(options)
}

// the shell of a kind of game, from its first prompt to its exit
pub fn run_shell<K: GameKind, const LEAN: bool>(options: ShellOptions) -> error::Returns<()>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    let ShellOptions {
        quiet,
        memory,
        threads,
        rules,
        parts,
        coordinates,
    } = options;
    let commands = shell_session::commands::shared_commands::<K>();
    let terminal = std::io::stdin().is_terminal();
    let mut rl = rlhelper::new_rl_editor(
        std::sync::Arc::clone(&commands),
        shell_session::commands::SHORT_FORMS,
        terminal,
    )?;
    // Ctrl+C at the prompt does nothing: the line typed stays
    rl.bind_sequence(rustyline::KeyEvent::ctrl('C'), rustyline::Cmd::Noop);
    let prompt = if terminal { ">> " } else { "" };
    // at a terminal, a sim or an endgame runs as a job, saying what it finds
    // above the prompt, through the line editor, on a thread of its own, in
    // the order said: the editor takes it only while it reads a line, and the
    // shell says a bot's move as it comes, whether or not a line is read
    let printer: Option<shell_session::Printer> = match terminal {
        true => {
            let mut printer = rl.create_external_printer()?;
            let (said, to_say) = std::sync::mpsc::channel::<String>();
            std::thread::Builder::new().spawn(move || {
                for text in to_say {
                    if printer.print(text).is_err() {
                        break;
                    }
                }
            })?;
            Some(std::sync::Arc::new(std::sync::Mutex::new(move |text| {
                Ok(said.send(text)?)
            })))
        }
        false => None,
    };
    let mut session = shell_session::Session::<K, LEAN>::new(
        quiet,
        memory,
        std::sync::Arc::new(rules),
        printer,
        commands,
    )?;
    if let Some(threads) = threads {
        session.use_threads(threads)?;
    }
    session.name_parts(parts);
    session.use_coordinates(coordinates.0, coordinates.1);
    // Ctrl+C never ends the shell (ctrl_c): it stops the command of a line
    // typed that runs here, a wait or a sleep typed, and a file sourced with
    // the command of it that runs; at any other time it does nothing
    let pause = session.pause();
    let sourcing = shell_session::Flag::default();
    let typing = shell_session::Flag::default();
    let interrupts = session.events();
    let (stops, typed, sourced) = (pause.clone(), typing.clone(), sourcing.clone());
    ctrlc::set_handler(move || ctrl_c(&typed, &sourced, &stops, &interrupts))?;
    // lines are read on a thread of their own, each once the shell has nothing
    // to run, so that the prompt shows while jobs run
    let (ready, read_ready) = std::sync::mpsc::channel::<()>();
    let reads = session.events();
    std::thread::Builder::new().spawn(move || {
        while read_ready.recv().is_ok() {
            let read = rl.readline(prompt).and_then(|text| {
                for line in shell_lines::commands(&text) {
                    rl.add_history_entry(line.text)?;
                }
                Ok(text)
            });
            // the terminal's size as the line was typed, for size to say
            let size = rl.dimensions().map_or(0, |(columns, rows)| {
                (u64::from(columns) << 32) | u64::from(rows)
            });
            shell_session::TERMINAL_SIZE.store(size, std::sync::atomic::Ordering::Relaxed);
            if reads.send(shell_session::Event::Read(read)).is_err() {
                break;
            }
        }
    })?;
    let mut shell = Shell {
        files: Default::default(),
        typed: Default::default(),
        waiting: None,
        reading: false,
        sourcing,
        terminal,
        asked: false,
    };
    let mut joiner = shell_lines::Joiner::new();
    loop {
        session.stop_late_jobs()?;
        // a wait typed waits for the files too
        let files_done =
            |n: Option<usize>| !(shell.files.iter()).any(|file| n.is_none_or(|n| file.number == n));
        let typed_waited = match &shell.waiting {
            Some(Waiting::Job(n)) => files_done(Some(*n)) && !session.job_running(*n),
            Some(Waiting::Jobs) => files_done(None) && !session.any_running(),
            Some(waiting) => waited(waiting, &session),
            None => false,
        };
        if typed_waited {
            shell.waiting = None;
        }
        if shell.waiting.is_none()
            && let Some(line) = shell.typed.pop_front()
        {
            // a Ctrl+C while it runs is its own, and done with once it ends
            typing.store(true, std::sync::atomic::Ordering::SeqCst);
            let went_on = run_line(&mut shell, &mut session, &line, true);
            typing.store(false, std::sync::atomic::Ordering::SeqCst);
            pause.store(false, std::sync::atomic::Ordering::SeqCst);
            if !went_on? {
                break;
            }
            continue;
        }
        if let Some((line, name)) = shell.next_file_line(&session) {
            if !run_file_line(&mut shell, &mut session, &line, &name)? {
                break;
            }
            continue;
        }
        // nothing to run: the next line may be typed, unless a line typed
        // waits; then whatever is heard first
        if shell.waiting.is_none() && !shell.reading {
            ready.send(())?;
            shell.reading = true;
            session.prompt_shown(terminal);
        }
        match session.next_event(shell.next_time(&session)) {
            Some(shell_session::Event::Read(read)) => {
                shell.reading = false;
                session.prompt_shown(false);
                match read {
                    // a paste of several lines comes back as one: each command
                    // of them is run in the order pasted
                    Ok(text) => shell.typed.extend(
                        shell_lines::typed(&text)
                            .filter_map(|line| joiner.push(line))
                            .map(|line| line.text),
                    ),
                    Err(rustyline::error::ReadlineError::Interrupted) => {}
                    // the end of the input is an exit typed: at a terminal
                    // with moves not saved, it asks first as exit does
                    Err(rustyline::error::ReadlineError::Eof) => {
                        match joiner.finish() {
                            Some(shell_lines::Line { open: Some(at), .. }) => {
                                writeln!(session.out(), "{}", shell_lines::unclosed(at))?;
                            }
                            line => shell.typed.extend(line.map(|line| line.text)),
                        }
                        writeln!(std::io::stdout(), "exit")?;
                        shell.typed.push_back("exit".into());
                    }
                    Err(err) => {
                        writeln!(std::io::stdout(), "Error: {err}")?;
                        break;
                    }
                }
            }
            Some(shell_session::Event::Done(n, spawn)) => session.job_ended(n, spawn)?,
            Some(shell_session::Event::Interrupt) => {
                pause.store(false, std::sync::atomic::Ordering::SeqCst);
                shell.interrupted(&mut session)?;
            }
            None => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        File, Shell, Waiting, bang, ctrl_c, in_background, run_file_line, run_line, typed_rest,
        write_help,
    };
    use crate::shell_session::tests::{printing, session};
    use crate::shell_session::{Event, Session};

    // a shell of no files, its lines typed at a terminal or not
    fn shell(terminal: bool) -> Shell {
        Shell {
            files: Default::default(),
            typed: Default::default(),
            waiting: None,
            reading: false,
            sourcing: Default::default(),
            terminal,
            asked: false,
        }
    }

    // these lines typed at a terminal, one after another
    fn typed(shell: &mut Shell, session: &mut Session, lines: &[&str]) {
        for line in lines {
            assert!(run_line(shell, session, line, true).unwrap(), "{line}");
        }
    }

    // the job that ends next, taken in
    fn a_job_ends(session: &mut Session) {
        loop {
            if let Some(Event::Done(n, spawn)) = session.next_event(None) {
                return session.job_ended(n, spawn).unwrap();
            }
        }
    }

    // these lines in a file of this name, read by f, then gone
    fn with_file<T>(name: &str, lines: &str, f: impl FnOnce(&str) -> T) -> T {
        let dir = format!("{}/target", env!("CARGO_MANIFEST_DIR"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/shell-{name}-{}.txt", std::process::id());
        // typed to the shell, which reads a backslash as an escape
        let path = path.replace('\\', "/");
        std::fs::write(&path, lines).unwrap();
        let read = f(&path);
        std::fs::remove_file(&path).unwrap();
        read
    }

    #[test]
    fn a_setting_of_the_sims_ends_the_sim_job() {
        let ((mut session, _), mut shell) = (printing(), shell(true));
        let lines = ["new 7", "rack AETAETE", "sim 1000000"];
        typed(&mut shell, &mut session, &lines);
        assert!(session.job_running(1));
        typed(&mut shell, &mut session, &["sim split 1"]);
        assert!(!session.has_job(1));
    }

    #[test]
    fn a_file_waits_for_the_sim_it_starts() {
        let ((mut session, _), mut shell) = (printing(), shell(true));
        typed(&mut shell, &mut session, &["new 7", "rack AETAETE"]);
        with_file("job", "sim 1\nsim show 1\n", |path| {
            typed(&mut shell, &mut session, &[&format!(". {path}")]);
        });
        let (line, _) = shell.next_file_line(&session).unwrap();
        assert!(run_line(&mut shell, &mut session, &line.text, false).unwrap());
        assert!(shell.next_file_line(&session).is_none(), "the file waits");
        a_job_ends(&mut session);
        let (line, _) = shell.next_file_line(&session).unwrap();
        assert_eq!((&line.text[..], line.number), ("sim show 1", 2));
    }

    #[test]
    fn jobs_are_waited_for_sent_back_and_killed() {
        let ((mut session, said), mut shell) = (printing(), shell(true));
        session.prompt_shown(true);
        let last = || said.lock().unwrap().last().cloned().unwrap_or_default();
        let lines = ["new 7", "rack AETAETE", "sim 1000000", "fg 9"];
        typed(&mut shell, &mut session, &lines);
        assert_eq!(last(), "error: no job 9\n");
        typed(&mut shell, &mut session, &["fg 1"]);
        assert!(matches!(shell.waiting, Some(Waiting::Fg(1))));
        typed(&mut shell, &mut session, &["wait"]);
        assert!(matches!(shell.waiting, Some(Waiting::Jobs)));
        typed(&mut shell, &mut session, &["sleep -1"]);
        assert_eq!(last(), "error: sleep SECONDS\n");
        typed(&mut shell, &mut session, &["sleep 0"]);
        assert!(matches!(shell.waiting, Some(Waiting::Until(_))));
        typed(&mut shell, &mut session, &["bg"]);
        assert_eq!(
            last(),
            "error: no line of a file runs to send to the background\n"
        );
        shell.files.push_back(File {
            number: 9,
            name: "f".into(),
            lines: Vec::new(),
            total: 0,
            done: 0,
            waiting: Some(Waiting::Job(1)),
        });
        assert!(run_line(&mut shell, &mut session, "bg", false).unwrap());
        assert!(shell.files.front().unwrap().waiting.is_none());
        typed(&mut shell, &mut session, &["kill 1"]);
        assert!(!session.has_job(1));
        typed(&mut shell, &mut session, &["kill 1"]);
        assert_eq!(last(), "error: no job 1\n");
    }

    #[test]
    fn timeout_stops_a_job_once_its_time_has_passed() {
        let ((mut session, _), mut shell) = (printing(), shell(true));
        let lines = ["new 7", "rack AETAETE", "timeout 0.01 sim 1000000"];
        typed(&mut shell, &mut session, &lines);
        let deadline = session.next_deadline().unwrap();
        std::thread::sleep(deadline.saturating_duration_since(std::time::Instant::now()));
        session.stop_late_jobs().unwrap();
        assert!(!session.job_running(1));
    }

    #[test]
    fn bang_says_how_the_command_ended() {
        assert!(bang("exit 0").unwrap().success());
        assert_eq!(bang("exit 3").unwrap().code(), Some(3));
    }

    #[test]
    fn source_runs_every_line_of_a_file_and_of_one_it_names() {
        let ((mut session, _), mut shell) = (printing(), shell(false));
        let ran = with_file("inner", "play 8G AET\n", |inner| {
            let lines = format!("new 7\nrack AETAETE\nbogus\n. {inner}\nlist\n");
            with_file("outer", &lines, |outer| {
                typed(&mut shell, &mut session, &[&format!(". {outer}")]);
                let mut ran = Vec::new();
                while let Some((line, name)) = shell.next_file_line(&session) {
                    assert!(run_line(&mut shell, &mut session, &line.text, false).unwrap());
                    ran.push((name.contains("inner"), line.number, line.text));
                }
                ran
            })
        });
        let places = (ran.iter().map(|(inner, number, _)| (*inner, *number))).collect::<Vec<_>>();
        let outer = |number: usize| (false, number);
        assert_eq!(
            places,
            [outer(1), outer(2), outer(3), outer(4), (true, 1), outer(5)]
        );
        assert_eq!(ran[4].2, "play 8G AET");
        assert!(session.unsaved());
    }

    // a quote open where the inner file ends reaches no line of the outer
    #[test]
    fn a_files_open_quote_ends_with_the_file() {
        let ((mut session, said), mut shell) = (printing(), shell(false));
        session.prompt_shown(true);
        let inner = "note 'one\ntwo'\nnote 'three\nboard\n";
        with_file("open", inner, |inner| {
            let lines = format!("new 7\n. {inner}\nnote four\n");
            with_file("around", &lines, |outer| {
                typed(&mut shell, &mut session, &[&format!(". {outer}")]);
                while let Some((line, name)) = shell.next_file_line(&session) {
                    assert!(run_file_line(&mut shell, &mut session, &line, &name).unwrap());
                }
            });
        });
        typed(&mut shell, &mut session, &["log"]);
        let said = said.lock().unwrap().concat();
        let open = ":3> note 'three\nBad quoting: missing closing quote, opened on line 3\n";
        assert!(said.contains(open), "{said}");
        assert!(
            said.ends_with("new 7\nnote 'one\ntwo'\nnote four\n"),
            "{said}"
        );
    }

    // exit typed at a terminal while moves are unsaved asks first, and leaves
    // when typed again next; any other command between asks again. Not at a
    // terminal, from a file, or with nothing unsaved, it leaves at once
    #[test]
    fn exit_asks_first_at_a_terminal_while_moves_are_unsaved() {
        let mut played = session();
        let mut at_terminal = shell(true);
        let mut run = |shell: &mut Shell, line: &str, typed: bool| {
            run_line(shell, &mut played, line, typed).unwrap()
        };
        assert!(!run(&mut at_terminal, "exit", true));
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            assert!(run(&mut at_terminal, line, true));
        }
        assert!(run(&mut at_terminal, "exit", true));
        assert!(!run(&mut at_terminal, "exit", true));
        assert!(run(&mut at_terminal, "exit", true));
        assert!(run(&mut at_terminal, "", true));
        assert!(!run(&mut at_terminal, "exit", true));
        assert!(run(&mut at_terminal, "exit", true));
        assert!(run(&mut at_terminal, "board", true));
        assert!(run(&mut at_terminal, "exit", true));
        assert!(!run(&mut at_terminal, "exit", false));
        assert!(!run(&mut shell(false), "exit", true));
    }

    // the rest of a line as typed, after its first words, only where it splits
    // into the words given
    #[test]
    fn typed_rest_is_the_line_as_typed() {
        let words = |words: &[&str]| {
            words
                .iter()
                .map(|word| word.to_string())
                .collect::<Vec<_>>()
        };
        let line = "timeout  5 quote a  'b c' ";
        let rest = typed_rest(line, 2, &words(&["quote", "a", "b c"]));
        assert_eq!(rest, Some("quote a  'b c' "));
        assert_eq!(typed_rest(line, 2, &words(&["quote", "a"])), None);
        assert_eq!(typed_rest("timeout 5", 2, &words(&[])), Some(""));
        assert_eq!(typed_rest("timeout", 2, &words(&[])), None);
    }

    // help's lines for these sections, as write_help writes them
    fn help(sections: &[(&str, &[(&str, &str)])], word: Option<&str>, width: usize) -> String {
        let mut out = Vec::new();
        write_help(&mut out, sections, word, width).unwrap();
        String::from_utf8(out).unwrap()
    }

    const SECTIONS: &[(&str, &[(&str, &str)])] = &[
        (
            "Starting",
            &[
                ("new", "start a game"),
                (
                    "position BOARD scores P P",
                    "set the position to the board and scores given",
                ),
            ],
        ),
        (
            "Racks",
            &[("rack TILES", "give the side to move these tiles")],
        ),
    ];

    // each section its heading, then its rows, a blank line before each
    // heading but the first and before each row but a heading's first; each
    // row the command, two spaces, and what it does, wrapped at its spaces to
    // the width, its later lines indented two; unwrapped at width zero
    #[test]
    fn help_wraps_each_row_to_the_width() {
        assert_eq!(
            help(SECTIONS, None, 0),
            "Starting:\n\
             new  start a game\n\
             \n\
             position BOARD scores P P  set the position to the board and scores given\n\
             \n\
             Racks:\n\
             rack TILES  give the side to move these tiles\n"
        );
        assert_eq!(
            help(SECTIONS, None, 30),
            "Starting:\n\
             new  start a game\n\
             \n\
             position BOARD scores P P  set\n  \
             the position to the board\n  \
             and scores given\n\
             \n\
             Racks:\n\
             rack TILES  give the side to\n  \
             move these tiles\n"
        );
        // a line holds the width exactly; a word longer than a line goes on
        // one of its own
        let one = |command, what, width| help(&[("H", &[(command, what)])], None, width);
        assert_eq!(one("ab", "cd ef", 9), "H:\nab  cd ef\n");
        assert_eq!(one("ab", "cd ef", 8), "H:\nab  cd\n  ef\n");
        assert_eq!(one("ab", "abcdefghij k", 6), "H:\nab\n  abcdefghij\n  k\n");
        // every line within the width but those of one long word
        let wrapped = help(SECTIONS, None, 12);
        assert!(
            wrapped
                .lines()
                .all(|line| line.len() <= 12 || !line.trim_start().contains(' ')),
            "{wrapped}"
        );
    }

    // help with a word: only the rows naming it in their command or what they
    // do, case ignored, each under its heading, a heading shown only over a
    // row found (its own words not searched); none found, it says so
    #[test]
    fn help_word_lists_only_the_rows_naming_it() {
        assert_eq!(
            help(SECTIONS, Some("TILES"), 0),
            "Racks:\n\
             rack TILES  give the side to move these tiles\n"
        );
        assert_eq!(
            help(SECTIONS, Some("the"), 0),
            "Starting:\n\
             position BOARD scores P P  set the position to the board and scores given\n\
             \n\
             Racks:\n\
             rack TILES  give the side to move these tiles\n",
            "both position and rack say the"
        );
        assert_eq!(
            help(SECTIONS, Some("scores p"), 0),
            help(&[("Starting", &SECTIONS[0].1[1..])], None, 0)
        );
        assert_eq!(
            help(SECTIONS, Some("Zebra"), 40),
            "no command names Zebra\n"
        );
        assert_eq!(
            help(SECTIONS, Some("Racks"), 40),
            "no command names Racks\n"
        );
        // every command of the shell's own help finds its own row
        let sections = super::shell_session::COMMANDS;
        for (command, _) in sections.iter().flat_map(|(_, rows)| rows.iter()) {
            let found = help(sections, Some(command), 0);
            assert!(
                found
                    .lines()
                    .any(|line| line.starts_with(&format!("{command}  "))),
                "{command}"
            );
        }
    }

    // each command that takes a seed says in its help what a seed may be, and
    // help shows no row with the word it is said in place of
    #[test]
    fn help_says_what_a_seed_may_be_where_one_is_taken() {
        let sections = super::shell_session::COMMANDS;
        let all = help(sections, None, 0);
        assert!(!all.contains("SEED_FORMS"));
        let forms = super::shell_session::GameSeed::forms();
        assert!(forms.contains("0x and 64 hex digits"), "{forms}");
        for command in [
            "new [SEED]",
            "position FEN",
            "threats ... --seed S",
            "sim new [",
        ] {
            let row = (all.lines())
                .find(|line| line.starts_with(command))
                .unwrap();
            assert!(row.contains(&forms), "{row}");
        }
    }

    // every row of the shell's own help is under exactly one heading: no
    // section empty, no heading twice, no command in two sections or twice in
    // one, and help without a word shows each row once
    #[test]
    fn help_puts_each_command_under_one_heading() {
        let sections = super::shell_session::COMMANDS;
        let mut headings = crate::fash::MyHashSet::default();
        let mut commands = crate::fash::MyHashMap::default();
        for (heading, rows) in sections {
            assert!(!rows.is_empty(), "{heading}");
            assert!(headings.insert(*heading), "{heading}");
            for (command, _) in *rows {
                assert_eq!(commands.insert(*command, *heading), None, "{command}");
            }
        }
        let all = help(sections, None, 0);
        for (command, heading) in commands {
            assert_eq!(
                all.lines()
                    .filter(|line| line.starts_with(&format!("{command}  ")))
                    .count(),
                1,
                "{command} under {heading}"
            );
        }
        assert_eq!(
            all.lines().filter(|line| line.ends_with(':')).count(),
            sections.len()
        );
    }

    #[test]
    #[inline]
    fn ctrl_c_stops_a_files_command_and_is_heard() {
        // while a file's line runs here, Ctrl+C raises the flag that stops its
        // command, and the shell hears it, as it does at the prompt (not while
        // a typed line runs, whose command it stops instead, unheard)
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let [typing, sourcing, pause] = [false; 3].map(std::sync::atomic::AtomicBool::new);
        let (events, heard) = std::sync::mpsc::channel();
        ctrl_c(&typing, &sourcing, &pause, &events);
        assert!(!pause.load(seq_cst));
        assert!(matches!(
            heard.try_recv(),
            Ok(super::shell_session::Event::Interrupt)
        ));
        sourcing.store(true, seq_cst);
        ctrl_c(&typing, &sourcing, &pause, &events);
        assert!(pause.load(seq_cst));
        assert!(matches!(
            heard.try_recv(),
            Ok(super::shell_session::Event::Interrupt)
        ));
    }

    #[test]
    #[inline]
    fn ctrl_c_stops_a_typed_command_and_nothing_else() {
        // while a line typed runs here, Ctrl+C raises the flag that stops its
        // command, and the shell hears nothing, so that no file stops
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let [typing, sourcing, pause] = [true, true, false].map(std::sync::atomic::AtomicBool::new);
        let (events, heard) = std::sync::mpsc::channel();
        ctrl_c(&typing, &sourcing, &pause, &events);
        assert!(pause.load(seq_cst));
        assert!(heard.try_recv().is_err());
    }

    // a line runs in the background only when it ends with an & that sh would
    // read so: neither quoted nor escaped, a space before it or not, not &&,
    // and with a command before it
    #[test]
    #[inline]
    fn only_an_unquoted_ampersand_at_the_end_runs_a_line_in_the_background() {
        for (line, before) in [
            (
                "gcg load https://example.com/x &",
                Some("gcg load https://example.com/x "),
            ),
            (
                "gcg load https://example.com/x&",
                Some("gcg load https://example.com/x"),
            ),
            ("sim 100 & ", Some("sim 100 ")),
            (r"gcg save a\\&", Some(r"gcg save a\\")),
            ("gcg save 'a'&", Some("gcg save 'a'")),
            (r"gcg save a\&", None),
            ("gcg save 'a&'", None),
            ("gcg save \"a&\"", None),
            ("gcg save a # b &", None),
            ("board", None),
            ("sim 100 &&", None),
            ("sim 100&&", None),
            ("&", None),
            (" & ", None),
        ] {
            assert_eq!(in_background(line), before, "{line}");
        }
        // an & quoted or escaped is the file name's, and gcg save writes that
        // file; the directory with / for \ (Windows takes either), since the
        // line is split as sh splits it and would read a \ as an escape
        let dir = format!(
            "{}/target/shell-ampersand-{}",
            env!("CARGO_MANIFEST_DIR").replace('\\', "/"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let mut played = session();
        let mut file_shell = shell(false);
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            assert!(run_line(&mut file_shell, &mut played, line, false).unwrap());
        }
        for (line, file) in [
            (format!(r"gcg save {dir}/a\&"), format!("{dir}/a&")),
            (format!("gcg save '{dir}/b&'"), format!("{dir}/b&")),
        ] {
            assert!(run_line(&mut file_shell, &mut played, &line, false).unwrap());
            let text = std::fs::read_to_string(&file).unwrap();
            assert!(text.contains(">p1: "), "{line}: {text}");
            std::fs::remove_file(&file).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }
}
