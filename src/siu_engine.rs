// Copyright (C) 2020-2026 Andy Kurnia.

// an engine that speaks SIU on its standard input and output: a front end sets
// its options and a position (a CGP line and the moves after it), then asks it
// to search; it answers each line as the protocol says, and reads on while it
// searches, to stop it, to say it is ready, or to quit. What it says for
// people goes to the error stream

use std::io::{BufRead as _, Write as _};
use wolges::error;

use super::shell_session;
use shell_session::commands::{ChallengeRule, Command, Per};
use shell_session::siu;

// the options it takes: each one's name and its line in the handshake, where
// {threads} is the cores available and {rule} the session's challenge rule as
// its default, if the option names it
const OPTIONS: &[(&str, &str)] = &[
    ("DataPath", "type string"),
    ("Lexicon", "type string"),
    ("Leaves", "type string"),
    (
        "ChallengeRule",
        "type combo {rule}var single var double var triple var five_point var ten_point",
    ),
    ("Threads", "type spin default {threads} min 1 max {threads}"),
];

// what a line asks for beyond its answer: a search, or the end
enum Next {
    On,
    Go(Box<siu::Go>),
    Quit,
}

// the engine between searches: its session (none while a search holds it), the
// directories its data files are found in, the lexicon and the leaves its
// options name (each as named, and the file read), and whether a position is
// set
struct Engine {
    session: Option<Box<shell_session::Session>>,
    data_path: Vec<String>,
    lexicon: Option<(String, std::path::PathBuf)>,
    leaves: String,
    read_lexicon: Option<std::path::PathBuf>,
    positioned: bool,
    words: Vec<&'static str>, // empty, its room lent to each line's words
}

impl Engine {
    fn new(session: Box<shell_session::Session>) -> Self {
        Self {
            session: Some(session),
            data_path: Vec::new(),
            lexicon: None,
            leaves: "none".to_string(),
            read_lexicon: None,
            positioned: false,
            words: Vec::new(),
        }
    }

    fn session(&mut self) -> &mut shell_session::Session {
        self.session.as_mut().expect("a session between searches")
    }

    // a line read while no search runs: what it says, and what it asks for;
    // its words split into the room kept for them, lent for the line and given
    // back empty (a vector of no words reused, whatever they borrow)
    fn line(&mut self, line: &str, say: &mut dyn FnMut(String)) -> Next {
        let mut words = (std::mem::take(&mut self.words).into_iter())
            .map(|_| "")
            .collect::<Vec<&str>>();
        words.extend(line.split_whitespace());
        let next = self.line_words(&words, say);
        words.clear();
        self.words = words.into_iter().map(|_| "").collect();
        next
    }

    // a line's words read while no search runs: what they say, and what they
    // ask for
    fn line_words(&mut self, words: &[&str], say: &mut dyn FnMut(String)) -> Next {
        let Some((&command, args)) = words.split_first() else {
            return Next::On;
        };
        match command {
            "siu" => {
                say(format!(
                    "id name wolges {}",
                    wolges::VERSION.replace(' ', "-")
                ));
                say(format!("id author {}", env!("CARGO_PKG_AUTHORS")));
                say("id protocol siu 0.3".to_string());
                say("capability gen sim infer endgame peg auto stream stop seed top".to_string());
                let threads = wolges::parallelism::available().to_string();
                let rule = (self.session().siu_challenge_rule())
                    .map_or_else(String::new, |rule| format!("default {rule} "));
                for (name, what) in OPTIONS {
                    say(format!(
                        "option name {name} {}",
                        what.replace("{threads}", &threads).replace("{rule}", &rule)
                    ));
                }
                say("siuok".to_string());
            }
            "isready" => say("readyok".to_string()),
            "siunewgame" | "stop" => {}
            "quit" => return Next::Quit,
            "setoption" => {
                if let Err(e) = self.set_option(args) {
                    say(format!("info string error {e}"));
                }
            }
            "position" => {
                self.positioned = false;
                match self.position(args) {
                    Ok(()) => self.positioned = true,
                    Err(e) => say(format!("info string error {e}")),
                }
            }
            "go" => {
                if !self.positioned {
                    say("info string error no-position".to_string());
                    return Next::On;
                }
                match siu::Go::read(args) {
                    Ok(go) => return Next::Go(Box::new(go)),
                    Err(e) => say(format!("info string error {e}")),
                }
            }
            "result" => {
                say(format!(
                    "info string error unsupported-result {}",
                    args.first().unwrap_or(&"")
                ));
                say("resultok".to_string());
            }
            command => say(format!("info string error unknown-command {command}")),
        }
        Next::On
    }

    // setoption name NAME [value VALUE]: the name read whatever its case, the
    // value as given (a file's name keeps its case)
    fn set_option(&mut self, args: &[&str]) -> Result<(), String> {
        let at = args
            .iter()
            .position(|word| word.eq_ignore_ascii_case("value"));
        let (name, value) = match at {
            Some(at) => (&args[..at], args[at + 1..].join(" ")),
            None => (args, String::new()),
        };
        let name = match name.split_first() {
            Some((word, name)) if word.eq_ignore_ascii_case("name") => name.join(" "),
            _ => return Err("bad-option setoption name NAME [value VALUE]".to_string()),
        };
        let name = name.to_ascii_lowercase();
        match name.as_str() {
            "datapath" => {
                self.data_path = (value.split(';'))
                    .filter(|dir| !dir.is_empty())
                    .map(String::from)
                    .collect();
            }
            "lexicon" if value.is_empty() => self.lexicon = None,
            "lexicon" => {
                let path = self.data_file(&value, &["kwg", "kbwg"])?;
                self.use_lexicon(&path)?;
                self.lexicon = Some((value, path));
            }
            "leaves" => {
                let (id, path) = match value.as_str() {
                    "" | "-" | "none" => ("none".to_string(), "-".into()),
                    _ => (value.clone(), self.data_file(&value, &["klv2", "klv"])?),
                };
                let line = format!("klv {}", error::ShellWord(&path));
                let command = Command::Setup(shell_session::commands::SetupCommand::Klv {
                    file: path,
                    racks: None,
                    racks_build: false,
                });
                self.run(&line, &command)
                    .map_err(|e| format!("data-not-found {value} {e}"))?;
                self.leaves = id;
            }
            "challengerule" => {
                let bonus = |points| ChallengeRule::Bonus {
                    points,
                    per: Some(Per::Word),
                };
                let (rule, said) = match value.to_ascii_lowercase().as_str() {
                    "single" => (ChallengeRule::Single, "single"),
                    "double" => (ChallengeRule::Double, "double"),
                    "triple" => (ChallengeRule::Triple, "triple"),
                    "five_point" => (bonus(5), "bonus 5 word"),
                    "ten_point" => (bonus(10), "bonus 10 word"),
                    _ => return Err(format!("bad-option ChallengeRule {value}")),
                };
                self.run(
                    &format!("challenges {said}"),
                    &Command::Setup(shell_session::commands::SetupCommand::Challenges { rule }),
                )
                .map_err(|e| format!("bad-option {e}"))?;
            }
            "threads" => {
                let n = (value.parse::<usize>())
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("bad-option Threads {value}"))?;
                self.session().siu_threads(n);
            }
            _ => return Err(format!("bad-option {name}")),
        }
        Ok(())
    }

    // a data file named: as it is, where it names a file, else the name with
    // each extension in each directory of the data path, in order
    fn data_file(&self, name: &str, extensions: &[&str]) -> Result<std::path::PathBuf, String> {
        if std::path::Path::new(name).is_file() {
            return Ok(name.into());
        }
        for dir in &self.data_path {
            for extension in extensions {
                let path = std::path::Path::new(dir).join(format!("{name}.{extension}"));
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
        Err(format!("data-not-found {name}"))
    }

    // the lexicon in this file used from here on, read once
    fn use_lexicon(&mut self, path: &std::path::Path) -> Result<(), String> {
        if self.read_lexicon.as_deref() != Some(path) {
            let command = Command::Setup(shell_session::commands::SetupCommand::Kwg {
                file: path.to_path_buf(),
            });
            let line = format!("kwg {}", error::ShellWord(path));
            let shown = path.display();
            self.run(&line, &command)
                .map_err(|e| format!("data-not-found {shown} {e}"))?;
            self.read_lexicon = Some(path.to_path_buf());
        }
        Ok(())
    }

    // a command of the session, logged as line, as if from a file
    fn run(&mut self, line: &str, command: &Command) -> error::Returns<()> {
        self.session().run(line, command, false)?;
        Ok(())
    }

    // position cgp CGP [moves MOVE ...]: the lexicon its lex names, where one
    // is found and it is not the one read, else the one the options name
    fn position(&mut self, args: &[&str]) -> Result<(), String> {
        let Some((&"cgp", rest)) = args.split_first() else {
            return Err("bad-position position cgp CGP [moves MOVE ...]".to_string());
        };
        let at = rest.iter().position(|word| *word == "moves");
        let (line, moves) = match at {
            Some(at) => (&rest[..at], &rest[at + 1..]),
            None => (rest, &[][..]),
        };
        let lex = (line.iter())
            .position(|word| *word == "-lex" || *word == "lex")
            .and_then(|at| line.get(at + 1))
            .map(|lex| lex.trim_end_matches(';').to_string());
        let wanted = match lex.map(|lex| self.data_file(&lex, &["kwg", "kbwg"])) {
            Some(Ok(path)) => Some(path),
            _ => self.lexicon.as_ref().map(|(_, path)| path.clone()),
        };
        if let Some(path) = wanted {
            self.use_lexicon(&path)?;
        }
        self.session().siu_position(&line.join(" "), moves)
    }
}

// a search run on a session, its lines said as it goes (Session::siu_go): the
// provenance, then what the mode says, then its best move, unless it was
// refused
fn search(
    session: &mut shell_session::Session,
    leaves: &str,
    go: &siu::Go,
    say: &mut dyn FnMut(String),
) {
    match session.siu_go(go, leaves, say) {
        Ok(best) => say(format!("bestmove {}", best.as_deref().unwrap_or("none"))),
        Err(e) => say(format!("info string error {e}")),
    }
}

// what the loop hears: a line read, the end of input, or a search's end
enum Heard {
    Line(String),
    End,
    Done,
}

// a line said on standard output, at once
fn say_out(text: String) {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{text}").ok();
    stdout.flush().ok();
}

// speak SIU on the standard input and output until quit or their end, for the
// rules given, within the memory given
pub fn run(
    game_config: wolges::game_config::GameConfig,
    memory_limit: Option<wolges::endgame::MemoryLimit>,
) -> error::Returns<()> {
    // what the session says for people goes to the error stream
    let printer: shell_session::Printer =
        std::sync::Arc::new(std::sync::Mutex::new(|text: String| {
            Ok(write!(std::io::stderr(), "{text}")?)
        }));
    let mut session = Box::new(shell_session::Session::new(
        true,
        memory_limit,
        std::sync::Arc::new(game_config),
        Some(printer),
        shell_session::commands::shared_commands(),
    )?);
    session.prompt_shown(true);
    let pause = session.pause();
    let mut engine = Engine::new(session);
    let (heard, hear) = std::sync::mpsc::channel();
    let lines = heard.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else {
                break;
            };
            if lines.send(Heard::Line(line)).is_err() {
                return;
            }
        }
        lines.send(Heard::End).ok();
    });
    let mut running: Option<std::thread::JoinHandle<Box<shell_session::Session>>> = None;
    let mut ending = false;
    while let Ok(next) = hear.recv() {
        let line = match next {
            Heard::Done => {
                if let Some(thread) = running.take() {
                    engine.session = Some(thread.join().map_err(|_| "the search failed")?);
                }
                if ending {
                    break;
                }
                continue;
            }
            Heard::End => {
                if running.is_none() {
                    break;
                }
                pause.store(true, std::sync::atomic::Ordering::SeqCst);
                ending = true;
                continue;
            }
            Heard::Line(line) => line,
        };
        // while a search runs: stop stops it, isready is answered, quit ends
        // it all, and any other line is busy
        if running.is_some() {
            match line.split_whitespace().next() {
                None => {}
                Some("stop") => pause.store(true, std::sync::atomic::Ordering::SeqCst),
                Some("isready") => say_out("readyok".to_string()),
                Some("quit") => {
                    pause.store(true, std::sync::atomic::Ordering::SeqCst);
                    ending = true;
                }
                Some(_) => say_out("info string error busy".to_string()),
            }
            continue;
        }
        match engine.line(&line, &mut say_out) {
            Next::On => {}
            Next::Quit => break,
            Next::Go(go) => {
                let mut session = engine.session.take().ok_or("no session")?;
                let (leaves, done) = (engine.leaves.clone(), heard.clone());
                pause.store(false, std::sync::atomic::Ordering::SeqCst);
                running = Some(std::thread::spawn(move || {
                    search(&mut session, &leaves, &go, &mut say_out);
                    done.send(Heard::Done).ok();
                    session
                }));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wolges::{bites, build, game_config, kwg};

    // every two- and three-letter word of A, E, and T
    fn tiny_lexicon_bytes() -> bites::Bites {
        const LETTERS: [u8; 3] = [1, 5, 20];
        let mut words = Vec::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        build::build_big(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap()
    }

    fn tiny_lexicon() -> kwg::Kwg<kwg::Node24> {
        kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&tiny_lexicon_bytes()).unwrap()
    }

    // an engine of the tiny lexicon, and what it says to each line in turn, a
    // go searched where it comes
    fn engine() -> Engine {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let printer: shell_session::Printer =
            std::sync::Arc::new(std::sync::Mutex::new(|_: String| Ok(())));
        let mut session = Box::new(
            shell_session::Session::new(
                true,
                None,
                game_config,
                Some(printer),
                shell_session::commands::shared_commands(),
            )
            .unwrap(),
        );
        session.prompt_shown(true);
        session
            .siu_use_kwg("tiny", std::sync::Arc::new(tiny_lexicon()))
            .unwrap();
        Engine::new(session)
    }

    fn answers(engine: &mut Engine, lines: &[&str]) -> Vec<String> {
        let mut said = Vec::new();
        for line in lines {
            let mut say = |text: String| said.push(text);
            match engine.line(line, &mut say) {
                Next::Go(go) => {
                    let leaves = engine.leaves.clone();
                    search(engine.session(), &leaves, &go, &mut say);
                }
                Next::On | Next::Quit => {}
            }
        }
        said
    }

    // a lexicon found in a data path whose name holds a space is logged as the
    // shell reads the line back: kwg and that file
    #[test]
    fn a_data_file_is_logged_as_one_word() {
        let dir = format!(
            "{}/target/siu data-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let file = format!("{dir}/tiny.kbwg");
        std::fs::write(&file, tiny_lexicon_bytes()).unwrap();
        let mut engine = engine();
        let said = answers(
            &mut engine,
            &[
                &format!("setoption name DataPath value {dir}"),
                "setoption name Lexicon value tiny",
            ],
        );
        assert!(said.is_empty(), "{said:?}");
        let log = shell_session::tests::log_of(engine.session());
        let words = shell_words::split(log.last().unwrap()).unwrap();
        assert_eq!(words, ["kwg", file.as_str()]);
        std::fs::remove_file(&file).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // the handshake names it, the protocol, what it does, and its options,
    // ending with siuok; isready is answered; an unknown command is said so
    #[test]
    fn the_handshake_says_what_it_does() {
        let mut engine = engine();
        let said = answers(&mut engine, &["siu", "isready", "hello there"]);
        assert!(said[0].starts_with("id name wolges "), "{said:?}");
        assert!(
            said.iter().any(|line| line == "id protocol siu 0.3"),
            "{said:?}"
        );
        let capability = said
            .iter()
            .find(|line| line.starts_with("capability "))
            .unwrap();
        for mode in ["gen", "sim", "infer", "endgame", "peg", "auto"] {
            assert!(
                capability.split(' ').any(|word| word == mode),
                "{capability}"
            );
        }
        assert!(
            said.iter()
                .any(|line| line.starts_with("option name Lexicon type string"))
        );
        // the challenge rule's default is the session's, and the most threads
        // the cores available
        assert!(said.iter().any(|line| {
            line.starts_with("option name ChallengeRule type combo default five_point var ")
        }));
        let threads = wolges::parallelism::available();
        assert!(said.contains(&format!(
            "option name Threads type spin default {threads} min 1 max {threads}"
        )));
        let at = said.iter().position(|line| line == "siuok").unwrap();
        assert_eq!(
            &said[at + 1..],
            ["readyok", "info string error unknown-command hello"]
        );
    }

    // go gen on a small position lists the best moves, each with its score,
    // equity, and leave, after the provenance, and ends with the best
    #[test]
    fn go_gen_lists_the_best_moves() {
        let mut engine = engine();
        let said = answers(
            &mut engine,
            &[
                "go gen",
                "position cgp 15/15/15/15/15/15/15/7T7/15/15/15/15/15/15/15 AET/ 0/2 0",
                "go gen top 3",
                "go gen only 8G.A(T)E H8.(T)E",
                "go gen top 1 bogus",
            ],
        );
        assert_eq!(said[0], "info string error no-position");
        assert!(
            said[1].starts_with("info string provenance engine=wolges/"),
            "{said:?}"
        );
        let moves = said
            .iter()
            .filter(|line| line.starts_with("info gen move "))
            .collect::<Vec<_>>();
        assert_eq!(moves.len(), 5, "{said:?}");
        let fields = moves[0].split(' ').collect::<Vec<_>>();
        assert_eq!(fields[4], "score");
        assert_eq!(fields[6], "eq");
        assert_eq!(fields[8], "leave");
        let best = said
            .iter()
            .find(|line| line.starts_with("bestmove "))
            .unwrap();
        assert_eq!(best, &format!("bestmove {}", fields[3]));
        assert!(
            said.iter()
                .any(|line| line.starts_with("info gen move 8G.A(T)E score "))
        );
        assert!(
            said.iter()
                .any(|line| line == "info string error bad-go bogus"),
            "{said:?}"
        );
        assert_eq!(
            said.iter()
                .filter(|line| line.starts_with("bestmove "))
                .count(),
            2
        );
    }

    // a word of go that the mode takes no notice of is said so once, each
    // alone (a pre-endgame's depth, and also only where given); and go threads
    // past the cores available runs on them all, as setoption Threads does
    #[test]
    fn go_says_each_word_it_ignores_and_takes_the_threads_it_can() {
        let mut engine = engine();
        let said = answers(
            &mut engine,
            &[
                "position cgp 15/15/15/15/15/15/15/7T7/15/15/15/15/15/15/15 AET/ 0/2 0",
                "go peg depth 3 movetime 1",
                "go sim iterations 1 threads 100000",
            ],
        );
        let ignored = (said.iter())
            .filter(|line| line.starts_with("info string ignored "))
            .collect::<Vec<_>>();
        assert_eq!(ignored, ["info string ignored depth"], "{said:?}");
        let threads = wolges::parallelism::available();
        assert!(
            said.iter().any(|line| line.starts_with("info sim status ")
                && line.ends_with(&format!(" threads {threads}"))),
            "{said:?}"
        );
    }

    // the moves after the position are played in it, and the last mover's move
    // can be inferred; a move that is none is refused
    #[test]
    fn moves_play_on_and_the_last_is_inferred() {
        let mut engine = engine();
        let said = answers(
            &mut engine,
            &[
                "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AET/ 0/0 0 moves 8G.TEA.AEETT",
                "go infer top 2",
                "position cgp 15/15/15/15/15/15/15/7T7/15/15/15/15/15/15/15 AET/ 0/2 0 moves 8Z.X",
            ],
        );
        assert!(
            said.iter()
                .any(|line| line.starts_with("info infer leaves ")),
            "{said:?}"
        );
        assert!(said.iter().any(|line| line == "bestmove none"), "{said:?}");
        assert!(
            said.last().unwrap().starts_with("info string error bad-"),
            "{said:?}"
        );
    }
}
