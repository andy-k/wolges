// Copyright (C) 2020-2026 Andy Kurnia.

use wolges::endgame_watch;
use wolges::{error, text};

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;
use wolges::game_args;
mod rlhelper;
use wolges::shell_session;
#[cfg(test)]
mod shell_toys;
use wolges::siu_engine;

use rustyline::ExternalPrinter as _;
use std::io::{IsTerminal, Write};

// --help says what the shell takes, --version which commit it was built from
#[derive(clap::Parser)]
#[command(
    about = "an interactive shell that keeps a game its commands build (help lists them)",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(arg(wolges::twin!(siu, "no-siu")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(long, help = "print no progress (until progress on)")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[arg(
        long,
        value_name = "GB",
        default_value_t = endgame_watch::DEFAULT_MAX_MEMORY_GB,
        help = "keep the program within GB gigabytes (10^9 bytes each; 0: no limit): an \
                endgame's table grows only while it fits"
    )]
    max_memory: f64,
    #[arg(long, allow_negative_numbers = true, help = wolges::parallelism::THREADS_HELP)]
    threads: Option<i64>,
    #[arg(
        long,
        help = "speak SIU on the standard input and output in place of the shell, an engine for \
                a front end"
    )]
    #[arg(overrides_with = "siu_twin")]
    siu: bool,
    #[command(flatten)]
    game: game_args::GameArgs,
}

use wolges::shell_driver::{Shell, Waiting, ctrl_c, run_line, waited};

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    if cli.siu {
        return Ok(siu_engine::run(
            cli.game.make_game_config()?,
            endgame_watch::memory_limit(cli.max_memory)?,
        )?);
    }
    let commands = shell_session::commands::shared_commands();
    let mut rl = rlhelper::new_rl_editor(
        std::sync::Arc::clone(&commands),
        shell_session::commands::SHORT_FORMS,
    )?;
    // Ctrl+C at the prompt does nothing: the line typed stays
    rl.bind_sequence(rustyline::KeyEvent::ctrl('C'), rustyline::Cmd::Noop);
    let terminal = std::io::stdin().is_terminal();
    let prompt = if terminal { ">> " } else { "" };
    // at a terminal, a sim or an endgame runs as a job, saying what it finds
    // above the prompt, through the line editor, on a thread of its own, in
    // the order said: the editor takes it only while it reads a line, and the
    // shell says a bot's move as it comes, whether or not a line is read
    let printer: Option<shell_session::Printer> = match terminal {
        true => {
            let mut printer = rl.create_external_printer()?;
            let (said, to_say) = std::sync::mpsc::channel::<String>();
            std::thread::spawn(move || {
                for text in to_say {
                    if printer.print(text).is_err() {
                        break;
                    }
                }
            });
            Some(std::sync::Arc::new(std::sync::Mutex::new(move |text| {
                Ok(said.send(text)?)
            })))
        }
        false => None,
    };
    let mut session = shell_session::Session::new(
        cli.quiet,
        endgame_watch::memory_limit(cli.max_memory)?,
        std::sync::Arc::new(cli.game.make_game_config()?),
        printer,
        commands,
    )?;
    if let Some(threads) = cli.threads {
        session.use_threads(threads)?;
    }
    session.name_parts(&cli.game)?;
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
    std::thread::spawn(move || {
        while read_ready.recv().is_ok() {
            let read = rl.readline(prompt).and_then(|text| {
                for line in text::lines(&text) {
                    rl.add_history_entry(line)?;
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
    });
    let mut shell = Shell {
        files: Default::default(),
        typed: Default::default(),
        waiting: None,
        reading: false,
        sourcing,
        terminal,
        asked: false,
    };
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
        if let Some((line, name, line_num)) = shell.next_file_line(&session) {
            writeln!(session.out(), "{name}:{line_num}> {line}")?;
            shell
                .sourcing
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let went_on = run_line(&mut shell, &mut session, &line, false);
            shell
                .sourcing
                .store(false, std::sync::atomic::Ordering::SeqCst);
            if !went_on? {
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
                    // a paste of several lines comes back as one: each line is
                    // a command of its own, run in the order pasted
                    Ok(text) => shell.typed.extend(text::lines(&text).map(String::from)),
                    Err(rustyline::error::ReadlineError::Interrupted) => {}
                    // the end of the input is an exit typed: at a terminal
                    // with moves not saved, it asks first as exit does
                    Err(rustyline::error::ReadlineError::Eof) => {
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
