// Copyright (C) 2020-2027 Andy Kurnia.

// a toy test for each library the crate uses through its public interface
// (clap, serde with serde_json, rand with rand_xoshiro, csv, and ryu; the
// shell's own in shell_toys), on toy types: each takes every feature of its
// library that the crate uses, once, both ways where the crate uses both, so
// that an upgrade that changes one of them fails here, apart from the tests of
// the crate's own code

mod clap_toy {
    use clap::{CommandFactory as _, FromArgMatches as _, Parser as _};

    // a word read by a function of ours, as goto reads N or end
    #[derive(Clone)]
    enum Upto {
        End,
        At(usize),
    }

    fn upto(word: &str) -> Result<Upto, std::num::ParseIntError> {
        match word {
            "end" => Ok(Upto::End),
            _ => word.parse().map(Upto::At),
        }
    }

    // a word read by its FromStr, as a seed is
    #[derive(Clone)]
    struct Even(u64);

    impl std::str::FromStr for Even {
        type Err = String;

        fn from_str(s: &str) -> Result<Self, Self::Err> {
            match s.parse::<u64>() {
                Ok(n) if n % 2 == 0 => Ok(Self(n)),
                _ => Err(format!("{s:?} is not an even number")),
            }
        }
    }

    // a path, read as clap reads any OsString and then mapped, ~ to /home
    fn path() -> impl clap::builder::TypedValueParser<Value = std::path::PathBuf> {
        let names = clap::builder::OsStringValueParser::new();
        clap::builder::TypedValueParser::map(names, |name| match name == "~" {
            true => std::path::PathBuf::from("/home"),
            false => name.into(),
        })
    }

    // a long name given by a constant
    const TILES_KEY: &str = "tiles";

    #[derive(Clone, clap::ValueEnum)]
    enum Picker {
        Hasty,
        Simmer,
        #[value(name = "plain+reversed")]
        PlainReversed,
    }

    // options flattened into a command, under a heading of their own
    #[derive(clap::Args)]
    #[command(next_help_heading = "Game")]
    struct Game {
        #[arg(long, value_name = "NAME", help = "a preset, by its name")]
        preset: Option<String>,
        #[arg(
            long,
            value_name = "FILE",
            value_hint = clap::ValueHint::FilePath,
            conflicts_with = "preset",
            help = "a preset file"
        )]
        preset_file: Option<std::path::PathBuf>,
        #[arg(long = TILES_KEY, value_name = "NAME")]
        tiles: Option<String>,
    }

    // subcommands flattened into another list of them
    #[derive(clap::Subcommand)]
    enum Moves {
        // the number, if given, comes before the tiles
        #[command(allow_missing_positional = true)]
        Rack { n: Option<usize>, tiles: String },
        Play {
            #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
            #[arg(value_name = "MOVE")]
            play: Vec<String>,
        },
        Bonus {
            #[arg(allow_negative_numbers = true)]
            points: i32,
        },
        Back {
            #[arg(default_value_t = 1)]
            n: usize,
        },
        Goto {
            #[arg(value_parser = upto, value_name = "N|end")]
            n: Upto,
        },
        #[command(arg(crate::twin!(same, "no-same")))]
        New {
            #[arg(long)]
            #[arg(overrides_with = "same_twin")]
            same: bool,
            #[arg(long, value_name = "N", allow_negative_numbers = true)]
            #[arg(conflicts_with_all = ["swap"])]
            rotate: Option<i64>,
            #[arg(long, conflicts_with = "random")]
            swap: bool,
            #[arg(long)]
            random: bool,
            seed: Option<Even>,
        },
        Nick {
            n: usize,
            #[arg(required_unless_present = "nick")]
            name: Option<String>,
            #[arg(long, value_name = "NICK")]
            nick: Option<String>,
        },
        Save {
            #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
            file: std::path::PathBuf,
        },
    }

    // where a load reads from: exactly one of them
    #[derive(clap::Args)]
    #[group(required = true, multiple = false)]
    struct Load {
        file: Option<String>,
        #[arg(short = 'w', long, value_name = "ID")]
        woogles: Option<String>,
        #[arg(short = 'u', long, value_name = "URL")]
        url: Option<String>,
    }

    // a nested subcommand, its arguments built only when it is read (defer,
    // which would build them after a mut_arg naming one of them)
    #[derive(clap::Subcommand)]
    #[command(defer = true)]
    enum SimWhat {
        Show { n: usize },
    }

    #[derive(clap::Subcommand)]
    enum Task {
        #[command(flatten)]
        Moves(Moves),
        #[command(arg_required_else_help = true)]
        #[command(mut_arg("preset", |arg| {
            arg.long(None)
                .index(1)
                .help("a preset, by its name")
        }))]
        #[command(mut_arg("preset_file", |arg| arg.long("file").value_parser(path())))]
        Preset(Game),
        #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
        Sim {
            #[arg(required = true)]
            #[arg(value_name = "ITERS")]
            iterations: Option<u64>,
            #[command(subcommand)]
            what: Option<SimWhat>,
        },
        Review {
            #[arg(long, num_args = 0..=1, value_name = "SECONDS")]
            endgame: Option<Option<f64>>,
            #[arg(long, num_args = 2, value_names = ["K", "N"])]
            top: Vec<usize>,
            #[arg(long, num_args = 1.., value_name = "MOVE")]
            only: Vec<String>,
            #[arg(num_args = 0..=2, value_name = "MOVE")]
            moves: Vec<String>,
        },
        Load(Load),
        #[command(name = "klv-anagram+", about = "list every superanagram")]
        Anagram {
            #[arg(long = "klv-format", value_name = "N", value_parser = ["16"])]
            format: Option<String>,
        },
        Mode {
            #[arg(long, value_enum, default_value_t = Picker::Hasty, help = "the picker")]
            mover: Picker,
            #[arg(long, required_if_eq_any([("mover", "simmer"), ("mover", "plain+reversed")]))]
            iters: Option<u64>,
            #[arg(long)]
            csv: bool,
            #[arg(long, requires = "csv", required_if_eq("csv", "true"))]
            column: Option<std::num::NonZeroUsize>,
            #[arg(long, value_name = "FILE", default_value = "-", requires = "batch")]
            out: String,
            #[arg(long, value_name = "FILE", conflicts_with_all = ["csv"])]
            batch: Option<String>,
        },
        Exchanges {
            #[arg(
                long,
                value_name = "YOURS,THEIRS",
                num_args = 2,
                value_delimiter = ',',
                default_values_t = [0, 0],
                value_parser = clap::value_parser!(i16).range(0..)
            )]
            made: Vec<i16>,
            #[arg(
                long,
                allow_negative_numbers = true,
                value_parser = clap::value_parser!(i8).range(-5..)
            )]
            tilt: Option<i8>,
        },
    }

    // a program's command line, its task a subcommand
    #[derive(clap::Parser)]
    #[command(
        name = "toy",
        about = "a toy program",
        version = "1.2.3",
        mut_arg("preset", |preset| preset.default_value("english"))
    )]
    #[command(arg(crate::twin!(lean, "no-lean")))]
    #[command(after_help = "the help's last line")]
    struct Cli {
        #[arg(long, help = "a switch")]
        #[arg(overrides_with = "lean_twin")]
        lean: bool,
        #[command(subcommand)]
        task: Task,
        #[command(flatten)]
        game: Game,
    }

    // a line of a shell: its words, with no program name, are one command
    #[derive(clap::Parser)]
    #[command(
        no_binary_name = true,
        disable_help_subcommand = true,
        disable_help_flag = true,
        color = clap::ColorChoice::Never
    )]
    struct Line {
        #[command(subcommand)]
        command: Moves,
    }

    // a command line read by hand, with no derive: a switch pair and a value
    // for each of a list of keys, a task, and options of its own
    struct Lab {
        threads: Option<std::num::NonZeroUsize>,
        rules: Rules,
        task: LabTask,
    }

    struct Rules {
        keys: Vec<(&'static str, String)>,
    }

    // each key and the values it takes, yes|no a switch pair
    const KEYS: &[(&str, &str)] = &[("challenge", "double|single"), ("bingo", "yes|no")];

    impl clap::FromArgMatches for Rules {
        fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
            let mut rules = Self { keys: Vec::new() };
            rules.update_from_arg_matches(matches)?;
            Ok(rules)
        }

        fn update_from_arg_matches(
            &mut self,
            matches: &clap::ArgMatches,
        ) -> Result<(), clap::Error> {
            for &(key, values) in KEYS {
                let value = match values {
                    "yes|no" if matches.get_flag(key) => Some("yes".to_string()),
                    "yes|no" if matches.get_flag(&format!("no-{key}")) => Some("no".to_string()),
                    "yes|no" => None,
                    _ => matches.get_one::<String>(key).cloned(),
                };
                if let Some(value) = value {
                    self.keys.push((key, value));
                }
            }
            Ok(())
        }
    }

    impl clap::Args for Rules {
        fn augment_args(command: clap::Command) -> clap::Command {
            command.args(KEYS.iter().flat_map(|&(key, values)| match values {
                "yes|no" => {
                    let no = format!("no-{key}");
                    vec![
                        clap::Arg::new(key)
                            .long(key)
                            .action(clap::ArgAction::SetTrue)
                            .overrides_with(&no),
                        clap::Arg::new(&no)
                            .long(&no)
                            .action(clap::ArgAction::SetTrue)
                            .overrides_with(key),
                    ]
                }
                _ => vec![clap::Arg::new(key).long(key).value_name(values)],
            }))
        }

        fn augment_args_for_update(command: clap::Command) -> clap::Command {
            Self::augment_args(command)
        }
    }

    #[derive(clap::Args)]
    struct RunArgs {
        n: usize,
    }

    enum LabTask {
        Fit {
            games: u64,
            seed: Option<Even>,
            seeds: std::num::NonZeroU64,
            quiet: bool,
        },
        Run(RunArgs),
    }

    // a value clap has read for a required argument
    fn required<T: Clone + Send + Sync + 'static>(
        matches: &clap::ArgMatches,
        id: &str,
    ) -> Result<T, clap::Error> {
        (matches.get_one::<T>(id).cloned())
            .ok_or_else(|| clap::Error::new(clap::error::ErrorKind::MissingRequiredArgument))
    }

    impl clap::FromArgMatches for LabTask {
        fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
            match matches.subcommand() {
                Some(("fit", matches)) => Ok(Self::Fit {
                    games: required(matches, "games")?,
                    seed: matches.get_one::<Even>("seed").cloned(),
                    seeds: required(matches, "seeds")?,
                    quiet: matches.get_flag("quiet"),
                }),
                Some(("run", matches)) => Ok(Self::Run(RunArgs::from_arg_matches(matches)?)),
                _ => Err(clap::Error::new(clap::error::ErrorKind::MissingSubcommand)),
            }
        }

        fn update_from_arg_matches(
            &mut self,
            matches: &clap::ArgMatches,
        ) -> Result<(), clap::Error> {
            *self = Self::from_arg_matches(matches)?;
            Ok(())
        }
    }

    impl clap::Subcommand for LabTask {
        fn augment_subcommands(command: clap::Command) -> clap::Command {
            command
                .subcommand(
                    clap::Command::new("fit")
                        .about("fit a toy")
                        .arg(
                            clap::Arg::new("games")
                                .value_name("GAMES")
                                .required(true)
                                .value_parser(clap::value_parser!(u64))
                                .help("games a seed"),
                        )
                        .arg(
                            clap::Arg::new("seed")
                                .long("seed")
                                .value_parser(|s: &str| s.parse::<Even>()),
                        )
                        .arg(
                            clap::Arg::new("seeds")
                                .long("seeds")
                                .required(true)
                                .value_parser(clap::value_parser!(std::num::NonZeroU64)),
                        )
                        .arg(
                            clap::Arg::new("quiet")
                                .long("quiet")
                                .action(clap::ArgAction::SetTrue)
                                .overrides_with("quiet_twin"),
                        )
                        .arg(crate::twin!(quiet, "no-quiet")),
                )
                .subcommand(<RunArgs as clap::Args>::augment_args(clap::Command::new(
                    "run",
                )))
        }

        fn augment_subcommands_for_update(command: clap::Command) -> clap::Command {
            Self::augment_subcommands(command)
        }

        fn has_subcommand(name: &str) -> bool {
            matches!(name, "fit" | "run")
        }
    }

    impl clap::FromArgMatches for Lab {
        fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
            Ok(Self {
                threads: (matches.get_one::<std::num::NonZeroUsize>("threads")).copied(),
                rules: clap::FromArgMatches::from_arg_matches(matches)?,
                task: clap::FromArgMatches::from_arg_matches(matches)?,
            })
        }

        fn update_from_arg_matches(
            &mut self,
            matches: &clap::ArgMatches,
        ) -> Result<(), clap::Error> {
            *self = Self::from_arg_matches(matches)?;
            Ok(())
        }
    }

    impl clap::CommandFactory for Lab {
        fn command() -> clap::Command {
            let command = clap::Command::new("lab")
                .about("a toy lab")
                .version("1.2.3")
                .arg(
                    clap::Arg::new("threads")
                        .long("threads")
                        .value_parser(clap::value_parser!(std::num::NonZeroUsize)),
                );
            let command = <LabTask as clap::Subcommand>::augment_subcommands(command)
                .subcommand_required(true)
                .arg_required_else_help(true);
            <Rules as clap::Args>::augment_args(command)
        }

        fn command_for_update() -> clap::Command {
            Self::command()
        }
    }

    impl clap::Parser for Lab {}

    // the error a read gave, which a read must give
    fn refused<T>(read: Result<T, clap::Error>) -> clap::Error {
        match read {
            Ok(_) => panic!("read where it should be refused"),
            Err(e) => e,
        }
    }

    // every clap feature the crate uses, on the toy commands: the derives and
    // the attributes each reads, the commands built and read by hand, the
    // matches, the errors and their kinds, the help, and what the shell reads
    // of a command's definition
    #[test]
    fn clap_reads_the_toy_commands() {
        use clap::error::ErrorKind;
        Cli::command().debug_assert();
        Line::command().debug_assert();
        Lab::command().debug_assert();
        let cli = |words: &[&str]| {
            Cli::try_parse_from(std::iter::once("toy").chain(words.iter().copied()))
        };
        let task = |words: &[&str]| cli(words).unwrap().task;
        let kind = |words: &[&str]| refused(cli(words)).kind();

        // a switch and its twin, the later winning; a flattened option given,
        // and one defaulted by mut_arg; a default_value_t
        let read = cli(&["--lean", "--no-lean", "--tiles", "t", "back"]).unwrap();
        assert!(!read.lean);
        assert_eq!(read.game.tiles.as_deref(), Some("t"));
        assert_eq!(read.game.preset.as_deref(), Some("english"));
        assert!(read.game.preset_file.is_none());
        assert!(matches!(read.task, Task::Moves(Moves::Back { n: 1 })));
        assert!(cli(&["--no-lean", "--lean", "back", "2"]).unwrap().lean);
        assert_eq!(
            kind(&["--preset", "x", "--preset-file", "y", "back"]),
            ErrorKind::ArgumentConflict
        );
        // a subcommand is required, the help shown where nothing is given
        assert_eq!(
            kind(&[]),
            ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        assert_eq!(kind(&["--lean"]), ErrorKind::MissingSubcommand);
        assert_eq!(kind(&["nope"]), ErrorKind::InvalidSubcommand);

        // a positional left out before the one that follows it
        let Task::Moves(Moves::Rack { n, tiles }) = task(&["rack", "AB"]) else {
            panic!("not rack");
        };
        assert_eq!((n, tiles.as_str()), (None, "AB"));
        assert!(matches!(
            task(&["rack", "2", "AB"]),
            Task::Moves(Moves::Rack { n: Some(2), .. })
        ));
        // every word after it, - and -- ones too
        let Task::Moves(Moves::Play { play }) = task(&["play", "-x", "--y", "z"]) else {
            panic!("not play");
        };
        assert_eq!(play, ["-x", "--y", "z"]);
        assert_eq!(kind(&["play"]), ErrorKind::MissingRequiredArgument);
        // a number below 0
        assert!(matches!(
            task(&["bonus", "-2"]),
            Task::Moves(Moves::Bonus { points: -2 })
        ));
        // a value parser of ours
        assert!(matches!(
            task(&["goto", "end"]),
            Task::Moves(Moves::Goto { n: Upto::End })
        ));
        assert!(matches!(
            task(&["goto", "7"]),
            Task::Moves(Moves::Goto { n: Upto::At(7) })
        ));
        assert_eq!(kind(&["goto", "x"]), ErrorKind::ValueValidation);
        // a twin on a subcommand, a FromStr value, a declared conflict
        let Task::Moves(Moves::New {
            same,
            rotate,
            swap,
            random,
            seed,
        }) = task(&["new", "--same", "--no-same", "--rotate", "-1", "4"])
        else {
            panic!("not new");
        };
        assert!(!same && !swap && !random);
        assert_eq!(rotate, Some(-1));
        assert!(matches!(seed, Some(Even(4))));
        assert_eq!(kind(&["new", "3"]), ErrorKind::ValueValidation);
        assert_eq!(
            kind(&["new", "--rotate", "1", "--swap"]),
            ErrorKind::ArgumentConflict
        );
        assert_eq!(
            kind(&["new", "--swap", "--random"]),
            ErrorKind::ArgumentConflict
        );
        // required unless another is present
        assert!(matches!(
            task(&["nick", "1", "--nick", "x"]),
            Task::Moves(Moves::Nick { name: None, .. })
        ));
        assert_eq!(kind(&["nick", "1"]), ErrorKind::MissingRequiredArgument);
        // a mapped path
        let Task::Moves(Moves::Save { file }) = task(&["save", "~"]) else {
            panic!("not save");
        };
        assert_eq!(file, std::path::Path::new("/home"));

        // options flattened into a subcommand and changed by mut_arg: a
        // positional now, and a flag renamed with a parser of its own; with
        // nothing given, the help
        assert_eq!(
            kind(&["preset"]),
            ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        let Task::Preset(game) = task(&["preset", "english"]) else {
            panic!("not preset");
        };
        assert_eq!(game.preset.as_deref(), Some("english"));
        let Task::Preset(game) = task(&["preset", "--file", "~"]) else {
            panic!("not preset");
        };
        assert!(game.preset.is_none());
        assert_eq!(
            game.preset_file.as_deref(),
            Some(std::path::Path::new("/home"))
        );
        assert_eq!(
            kind(&["preset", "x", "--file", "y"]),
            ErrorKind::ArgumentConflict
        );
        assert_eq!(
            kind(&["preset", "--preset", "x"]),
            ErrorKind::UnknownArgument
        );

        // a required positional or a nested subcommand, never both
        assert!(matches!(
            task(&["sim", "100"]),
            Task::Sim {
                iterations: Some(100),
                what: None
            }
        ));
        assert!(matches!(
            task(&["sim", "show", "2"]),
            Task::Sim {
                iterations: None,
                what: Some(SimWhat::Show { n: 2 })
            }
        ));
        assert_eq!(kind(&["sim"]), ErrorKind::MissingRequiredArgument);
        assert!(cli(&["sim", "5", "show", "2"]).is_err());

        // how many values each takes
        let review = |words: &[&str]| match task(words) {
            Task::Review {
                endgame,
                top,
                only,
                moves,
            } => (endgame, top, only, moves),
            _ => panic!("not review"),
        };
        assert_eq!(review(&["review"]), (None, vec![], vec![], vec![]));
        assert_eq!(review(&["review", "--endgame"]).0, Some(None));
        assert_eq!(review(&["review", "--endgame", "1.5"]).0, Some(Some(1.5)));
        assert_eq!(review(&["review", "--top", "3", "4", "a", "b"]).1, [3, 4]);
        assert_eq!(
            review(&["review", "--top", "3", "4", "a", "b"]).3,
            ["a", "b"]
        );
        assert_eq!(review(&["review", "--only", "a", "b"]).2, ["a", "b"]);
        assert_eq!(
            kind(&["review", "--top", "3"]),
            ErrorKind::WrongNumberOfValues
        );
        assert!(cli(&["review", "a", "b", "c"]).is_err());
        assert!(cli(&["review", "--only"]).is_err());

        // a group of which exactly one is given, short flags among them
        let Task::Load(load) = task(&["load", "-w", "123"]) else {
            panic!("not load");
        };
        assert_eq!(load.woogles.as_deref(), Some("123"));
        assert!(load.file.is_none() && load.url.is_none());
        assert!(matches!(
            task(&["load", "f"]),
            Task::Load(Load { file: Some(_), .. })
        ));
        assert_eq!(kind(&["load", "f", "-u", "x"]), ErrorKind::ArgumentConflict);
        assert_eq!(kind(&["load"]), ErrorKind::MissingRequiredArgument);

        // a subcommand's name of our own, and the values a flag takes
        assert!(matches!(
            task(&["klv-anagram+", "--klv-format", "16"]),
            Task::Anagram { format: Some(_) }
        ));
        assert_eq!(
            kind(&["klv-anagram+", "--klv-format", "17"]),
            ErrorKind::InvalidValue
        );

        // a value enum and its default; required where another has a value;
        // requires; a default that does not count as given
        let mode = |words: &[&str]| match task(words) {
            Task::Mode {
                mover,
                iters,
                csv,
                column,
                out,
                batch,
            } => (mover, iters, csv, column, out, batch),
            _ => panic!("not mode"),
        };
        let (mover, iters, csv, column, out, batch) = mode(&["mode"]);
        assert!(matches!(mover, Picker::Hasty));
        assert!(iters.is_none() && !csv && column.is_none() && batch.is_none());
        assert_eq!(out, "-");
        let (mover, iters, ..) = mode(&["mode", "--mover", "plain+reversed", "--iters", "3"]);
        assert!(matches!(mover, Picker::PlainReversed));
        assert_eq!(iters, Some(3));
        assert_eq!(
            kind(&["mode", "--mover", "simmer"]),
            ErrorKind::MissingRequiredArgument
        );
        assert_eq!(kind(&["mode", "--mover", "slow"]), ErrorKind::InvalidValue);
        assert_eq!(
            mode(&["mode", "--csv", "--column", "2"]).3.map(usize::from),
            Some(2)
        );
        assert_eq!(kind(&["mode", "--csv"]), ErrorKind::MissingRequiredArgument);
        assert_eq!(
            kind(&["mode", "--column", "2"]),
            ErrorKind::MissingRequiredArgument
        );
        assert_eq!(
            kind(&["mode", "--column", "0", "--csv"]),
            ErrorKind::ValueValidation
        );
        assert_eq!(
            kind(&["mode", "--out", "x"]),
            ErrorKind::MissingRequiredArgument
        );
        assert_eq!(mode(&["mode", "--batch", "b", "--out", "x"]).4, "x");
        assert_eq!(
            kind(&["mode", "--batch", "b", "--csv"]),
            ErrorKind::ArgumentConflict
        );

        // values split at a delimiter, their defaults, and ranges
        let exchanges = |words: &[&str]| match task(words) {
            Task::Exchanges { made, tilt } => (made, tilt),
            _ => panic!("not exchanges"),
        };
        assert_eq!(exchanges(&["exchanges"]), (vec![0, 0], None));
        // num_args counts the words given, each split at the delimiter after
        assert_eq!(exchanges(&["exchanges", "--made", "1", "2"]).0, [1, 2]);
        assert_eq!(
            exchanges(&["exchanges", "--made", "1,2", "3,4"]).0,
            [1, 2, 3, 4]
        );
        assert_eq!(
            kind(&["exchanges", "--made", "1,2"]),
            ErrorKind::WrongNumberOfValues
        );
        assert_eq!(exchanges(&["exchanges", "--tilt", "-5"]).1, Some(-5));
        assert_eq!(
            kind(&["exchanges", "--made", "1", "65536"]),
            ErrorKind::ValueValidation
        );
        assert_eq!(
            kind(&["exchanges", "--tilt", "-6"]),
            ErrorKind::ValueValidation
        );

        // the help, the version, and an error's text
        let help = refused(cli(&["--help"]));
        assert_eq!(help.kind(), ErrorKind::DisplayHelp);
        let help = help.to_string();
        assert!(help.starts_with("a toy program\n"), "{help}");
        assert!(
            help.contains("\nGame:\n") && help.contains("--preset <NAME>"),
            "{help}"
        );
        assert!(
            help.contains("--lean") && !help.contains("--no-lean"),
            "{help}"
        );
        assert!(help.trim_end().ends_with("the help's last line"), "{help}");
        let version = refused(cli(&["--version"]));
        assert_eq!(version.kind(), ErrorKind::DisplayVersion);
        assert_eq!(version.to_string(), "toy 1.2.3\n");
        let error = refused(cli(&["--nope", "back"])).to_string();
        assert!(error.starts_with("error: "), "{error}");
        let mut command = Cli::command();
        let long_help = command.render_long_help().to_string();
        assert!(long_help.contains("[default: english]"), "{long_help}");
        let sub_help = (command.find_subcommand_mut("review").unwrap())
            .render_help()
            .to_string();
        assert!(
            sub_help.contains("--top <K> <N>") && sub_help.contains("--endgame [<SECONDS>]"),
            "{sub_help}"
        );
        assert!(Cli::try_parse_from(["toy", "back"]).is_ok());
        assert!(matches!(
            Cli::parse_from(["toy", "back"]).task,
            Task::Moves(Moves::Back { .. })
        ));

        // what the shell reads of each command's definition, once built
        command.build();
        let names = (command.get_subcommands())
            .map(|sub| sub.get_name())
            .collect::<Vec<_>>();
        assert!(
            names.contains(&"rack") && names.contains(&"klv-anagram+"),
            "{names:?}"
        );
        let review_command = command.find_subcommand("review").unwrap();
        assert_eq!(review_command.get_visible_aliases().count(), 0);
        let arg = |command: &clap::Command, id: &str| {
            (command.get_arguments())
                .find(|arg| arg.get_id() == id)
                .unwrap()
                .clone()
        };
        let top = arg(review_command, "top");
        assert_eq!(top.get_num_args().unwrap().max_values(), 2);
        assert_eq!(top.get_long(), Some("top"));
        assert!(!top.is_positional());
        assert_eq!(
            arg(review_command, "moves")
                .get_num_args()
                .unwrap()
                .max_values(),
            2
        );
        assert_eq!(review_command.get_positionals().count(), 1);
        let play = arg(command.find_subcommand("play").unwrap(), "play");
        assert!(play.is_positional());
        assert!(matches!(play.get_action(), clap::ArgAction::Append));
        let load = command.find_subcommand("load").unwrap();
        assert_eq!(arg(load, "woogles").get_short(), Some('w'));
        let save = arg(command.find_subcommand("save").unwrap(), "file");
        assert!(matches!(save.get_value_hint(), clap::ValueHint::FilePath));
        let mover = arg(command.find_subcommand("mode").unwrap(), "mover");
        let values = (mover.get_value_parser().possible_values().unwrap())
            .filter(|value| !value.is_hide_set())
            .map(|value| value.get_name().to_string())
            .collect::<Vec<_>>();
        assert_eq!(values, ["hasty", "simmer", "plain+reversed"]);
        let twin = arg(&command, "lean_twin");
        assert!(twin.is_hide_set() && matches!(twin.get_action(), clap::ArgAction::SetTrue));

        // a shell's line: no program name, its commands changed once built,
        // then read from matches, with where each value was and how it came
        let mut line = Line::command()
            .override_usage("help [WORD]")
            .mut_subcommand("bonus", |sub| {
                (sub.mut_args(|arg| match arg.is_positional() {
                    true => arg.allow_hyphen_values(true),
                    false => arg,
                }))
                .allow_negative_numbers(false)
                .override_usage("bonus N")
                .about("points added")
            });
        line.build();
        let bonus_help = line
            .find_subcommand_mut("bonus")
            .unwrap()
            .render_help()
            .to_string();
        assert!(
            bonus_help.starts_with("points added\n") && bonus_help.contains("bonus N"),
            "{bonus_help}"
        );
        assert!(!bonus_help.contains('\x1b'));
        let matches = line.try_get_matches_from_mut(["bonus", "-2"]).unwrap();
        assert!(matches!(
            Line::from_arg_matches(&matches).unwrap().command,
            Moves::Bonus { points: -2 }
        ));
        let (name, sub) = matches.subcommand().unwrap();
        assert_eq!(name, "bonus");
        assert!(sub.try_get_raw("points").is_ok());
        assert_eq!(sub.indices_of("points").unwrap().collect::<Vec<_>>(), [1]);
        assert_eq!(
            sub.value_source("points"),
            Some(clap::parser::ValueSource::CommandLine)
        );
        let matches = line.try_get_matches_from_mut(["back"]).unwrap();
        let back = matches.subcommand_matches("back").unwrap();
        assert_eq!(
            back.value_source("n"),
            Some(clap::parser::ValueSource::DefaultValue)
        );
        let help = refused(line.try_get_matches_from_mut(["help"]));
        assert_eq!(help.kind(), ErrorKind::InvalidSubcommand);
        assert!(
            refused(line.try_get_matches_from_mut(["--help"])).kind() == ErrorKind::UnknownArgument
        );

        // the command line read by hand
        let lab = |words: &[&str]| {
            Lab::try_parse_from(std::iter::once("lab").chain(words.iter().copied()))
        };
        let read = lab(&[
            "--threads",
            "2",
            "--bingo",
            "--challenge",
            "double",
            "fit",
            "10",
            "--seeds",
            "3",
            "--seed",
            "4",
        ])
        .unwrap();
        assert_eq!(read.threads.map(usize::from), Some(2));
        assert_eq!(
            read.rules.keys,
            [
                ("challenge", "double".to_string()),
                ("bingo", "yes".to_string())
            ]
        );
        let LabTask::Fit {
            games,
            seed,
            seeds,
            quiet,
        } = read.task
        else {
            panic!("not fit");
        };
        assert_eq!((games, seeds.get(), quiet), (10, 3, false));
        assert!(matches!(seed, Some(Even(4))));
        let read = lab(&["--no-bingo", "run", "5"]).unwrap();
        assert_eq!(read.rules.keys, [("bingo", "no".to_string())]);
        assert!(matches!(read.task, LabTask::Run(RunArgs { n: 5 })));
        assert!(
            lab(&["--bingo", "--no-bingo", "run", "5"])
                .unwrap()
                .rules
                .keys
                == [("bingo", "no".to_string())]
        );
        assert!(matches!(
            lab(&["fit", "1", "--seeds", "1", "--quiet", "--no-quiet"])
                .unwrap()
                .task,
            LabTask::Fit { quiet: false, .. }
        ));
        assert_eq!(
            refused(lab(&[])).kind(),
            ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        assert_eq!(
            refused(lab(&["fit", "1", "--seeds", "0"])).kind(),
            ErrorKind::ValueValidation
        );
        assert_eq!(
            refused(lab(&["fit", "1", "--seeds", "1", "--seed", "3"])).kind(),
            ErrorKind::ValueValidation
        );
        assert!(<LabTask as clap::Subcommand>::has_subcommand("fit"));
        let none = clap::Command::new("none")
            .no_binary_name(true)
            .try_get_matches_from(Vec::<&str>::new())
            .unwrap();
        assert_eq!(
            LabTask::from_arg_matches(&none).err().map(|e| e.kind()),
            Some(ErrorKind::MissingSubcommand)
        );
    }
}

mod serde_toy {
    // an enum written with its variant's name in a field of its own, its
    // variants renamed
    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(tag = "action")]
    enum Action {
        #[serde(rename = "swap")]
        Swap { tiles: Box<[u8]> },
        #[serde(rename = "put")]
        Put {
            down: bool,
            at: i8,
            word: Box<[i8]>,
            score: i32,
        },
    }

    // a number written by a function of ours, and an enum flattened in
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Valued {
        #[serde(serialize_with = "whole_as_integer")]
        value: f64,
        #[serde(flatten)]
        action: Action,
    }

    // a whole number without its .0, else as serde writes an f64
    fn whole_as_integer<S: serde::Serializer>(
        value: &f64,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value.is_finite() && value.fract() == 0.0 {
            true => serializer.serialize_i64(*value as i64),
            false => serializer.serialize_f64(*value),
        }
    }

    // written by hand: a struct of fields, one of them a list of what it holds
    // mapped
    struct ByHand<'a>(&'a [u8]);

    impl serde::Serialize for ByHand<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeStruct;
            struct Negated<'a>(&'a [u8]);
            impl serde::Serialize for Negated<'_> {
                fn serialize<S: serde::Serializer>(
                    &self,
                    serializer: S,
                ) -> Result<S::Ok, S::Error> {
                    serializer.collect_seq(self.0.iter().map(|&x| -i16::from(x)))
                }
            }
            let mut written = serializer.serialize_struct("ByHand", 2)?;
            written.serialize_field("action", "swap")?;
            written.serialize_field("tiles", &Negated(self.0))?;
            written.end()
        }
    }

    // a request read under other names than its fields'
    #[derive(serde::Deserialize)]
    struct Question {
        rack: Vec<u8>,
        #[serde(rename = "board")]
        board_tiles: Vec<Vec<i8>>,
        #[serde(rename = "count")]
        max_gen: usize,
        lexicon: String,
    }

    // a line written and read again, every field its own type
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Record {
        game: u64,
        ply: u32,
        turn: u8,
        bag: usize,
        exchanges: i16,
        fen: String,
        racks: Vec<String>,
        equity: f64,
    }

    // every serde and serde_json feature the crate uses, on toy types: an
    // internally tagged enum with renamed variants, a field written by a
    // function of ours, a flattened field, Serialize written by hand, renamed
    // fields, each number type, strings, lists, lists of lists, boxed slices;
    // read from a string, written to a string, a pretty string, a value, and a
    // writer; json! and Value
    #[test]
    fn serde_writes_and_reads_the_toy_types() {
        let put = r#"{"action":"put","down":true,"at":-3,"word":[0,-1,26],"score":-7}"#;
        let action = serde_json::from_str::<Action>(put).unwrap();
        let Action::Put {
            down,
            at,
            word,
            score,
        } = &action
        else {
            panic!("not put");
        };
        assert!(*down && *at == -3 && word[..] == [0, -1, 26] && *score == -7);
        assert_eq!(serde_json::to_string(&action).unwrap(), put);
        let swap = r#"{"action":"swap","tiles":[0,255]}"#;
        let action = serde_json::from_str::<Action>(swap).unwrap();
        assert!(matches!(&action, Action::Swap { tiles } if tiles[..] == [0, 255]));
        assert_eq!(serde_json::to_string(&action).unwrap(), swap);
        assert!(serde_json::from_str::<Action>(r#"{"action":"pass"}"#).is_err());
        assert!(serde_json::from_str::<Action>(r#"{"action":"swap","tiles":[256]}"#).is_err());

        // the value first, then the flattened enum's fields, its tag first
        let valued = |value: f64| Valued {
            value,
            action: Action::Swap {
                tiles: Box::new([1]),
            },
        };
        let whole = serde_json::to_string(&valued(32.0)).unwrap();
        assert_eq!(whole, r#"{"value":32,"action":"swap","tiles":[1]}"#);
        assert_eq!(
            serde_json::to_string(&valued(-0.5)).unwrap(),
            r#"{"value":-0.5,"action":"swap","tiles":[1]}"#
        );
        assert_eq!(
            serde_json::to_value(valued(f64::NAN)).unwrap()["value"],
            serde_json::Value::Null
        );
        assert_eq!(
            serde_json::to_value(valued(f64::INFINITY)).unwrap()["value"].to_string(),
            "null"
        );
        let read = serde_json::from_str::<Valued>(&whole).unwrap();
        assert_eq!(read.value, 32.0);
        assert!(matches!(read.action, Action::Swap { .. }));
        let read =
            serde_json::from_str::<Valued>(r#"{"action":"swap","value":1.25,"tiles":[]}"#).unwrap();
        assert_eq!(read.value, 1.25);

        assert_eq!(
            serde_json::to_string(&ByHand(&[0, 2])).unwrap(),
            r#"{"action":"swap","tiles":[0,-2]}"#
        );

        let question = serde_json::from_str::<Question>(
            r#"{"rack":[1,0],"board":[[0,-1],[2,3]],"count":5,"lexicon":"x","other":null}"#,
        )
        .unwrap();
        assert_eq!(question.rack, [1, 0]);
        assert_eq!(question.board_tiles, [[0, -1], [2, 3]]);
        assert_eq!((question.max_gen, question.lexicon.as_str()), (5, "x"));
        assert!(
            serde_json::from_str::<Question>(r#"{"rack":[],"board":[],"max_gen":5,"lexicon":"x"}"#)
                .is_err()
        );

        // a line read and written again, unchanged
        let line = concat!(
            r#"{"game":18446744073709551615,"ply":4294967295,"turn":255,"bag":7,"#,
            r#""exchanges":-32768,"fen":"a\"b","racks":["","Q?"],"equity":-12.5}"#
        );
        let record = serde_json::from_str::<Record>(line).unwrap();
        assert_eq!(
            (record.game, record.ply, record.turn, record.bag),
            (u64::MAX, u32::MAX, u8::MAX, 7)
        );
        assert_eq!(
            (record.exchanges, record.fen.as_str(), record.equity),
            (i16::MIN, "a\"b", -12.5)
        );
        assert_eq!(record.racks, ["", "Q?"]);
        assert_eq!(serde_json::to_string(&record).unwrap(), line);
        let mut written = Vec::new();
        serde_json::to_writer(&mut written, &record).unwrap();
        assert_eq!(written, line.as_bytes());
        let pretty = serde_json::to_string_pretty(&serde_json::json!({"a": [1]})).unwrap();
        assert_eq!(pretty, "{\n  \"a\": [\n    1\n  ]\n}");
        assert!(serde_json::from_str::<Record>(&line.replace("-32768", "-32769")).is_err());

        // json! and a Value read and indexed
        let made = serde_json::json!({"gameId": "abc", "n": 2, "on": true, "none": null});
        assert_eq!(
            made.to_string(),
            r#"{"gameId":"abc","n":2,"none":null,"on":true}"#
        );
        let value = serde_json::from_str::<serde_json::Value>(&made.to_string()).unwrap();
        assert_eq!(value["gameId"], "abc");
        assert_eq!(value["n"].as_u64(), Some(2));
        assert_eq!(value["missing"], serde_json::Value::Null);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>("not json").unwrap_or_default(),
            serde_json::Value::Null
        );
    }
}

// a page's requests and answers (page.rs): each feature in each direction
mod page_toy {
    // a field the request must give, null among the values it may take
    fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
    where
        D: serde::Deserializer<'de>,
        T: serde::Deserialize<'de>,
    {
        <Option<T> as serde::Deserialize>::deserialize(deserializer)
    }

    // a field given, null among the values it may take; one left out takes its
    // default
    fn given<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
    where
        D: serde::Deserializer<'de>,
        T: serde::Deserialize<'de>,
    {
        T::deserialize(deserializer).map(Some)
    }

    // a play as a request names one, its variant's name in a field of its own
    #[derive(serde::Deserialize)]
    #[serde(tag = "action")]
    enum Play {
        #[serde(rename = "exchange")]
        Exchange { tiles: Box<[u8]> },
        #[serde(rename = "play")]
        Place {
            down: bool,
            idx: i8,
            word: Box<[i8]>,
            bonus: i32,
        },
    }

    // read both ways
    #[derive(serde::Deserialize, serde::Serialize)]
    struct Weighted {
        tiles: Vec<u8>,
        weight: f64,
    }

    // a nested request
    #[derive(serde::Deserialize)]
    struct Search {
        plies: u8,
        #[serde(deserialize_with = "nullable")]
        most: Option<usize>,
    }

    // a number, an object, or a play, whichever reads
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Pick {
        Index(usize),
        Id { id: u32 },
        Play(Play),
    }

    // a request, each type a request's field takes
    #[derive(serde::Deserialize)]
    struct Request {
        rack: Vec<u8>,
        #[serde(rename = "board")]
        board_tiles: Vec<Vec<i8>>,
        lexicon: String,
        count: usize,
        exchanges: i16,
        scores: Vec<i32>,
        turn: u8,
        zero_turns: u16,
        pass: bool,
        ms: f64,
        #[serde(deserialize_with = "nullable")]
        seed: Option<u64>,
        #[serde(deserialize_with = "nullable")]
        handle: Option<u32>,
        #[serde(deserialize_with = "nullable")]
        square: Option<[usize; 2]>,
        #[serde(deserialize_with = "nullable")]
        made: Option<[i16; 2]>,
        #[serde(deserialize_with = "nullable")]
        search: Option<Search>,
        #[serde(alias = "leaves")]
        kept: Vec<Weighted>,
        unseen: Vec<Vec<u8>>,
        plays: Vec<Play>,
        pick: Pick,
    }

    // a change to a request: a field left out stays, null among its values
    #[derive(serde::Deserialize)]
    struct Change {
        #[serde(default, deserialize_with = "given")]
        plies: Option<Option<usize>>,
        known: Option<Vec<u8>>,
    }

    // a count, a whole number where it fits, else a float
    #[derive(serde::Serialize)]
    #[serde(untagged)]
    enum Count {
        Exact(u128),
        Float(f64),
    }

    // a draw and those after it
    #[derive(serde::Serialize)]
    struct Draw {
        tiles: Vec<u8>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        drawn: Vec<Draw>,
    }

    // fields written into another's object
    #[derive(serde::Serialize)]
    struct Inner {
        n: u64,
        pair: [usize; 2],
    }

    // an answer, each type an answer's field takes
    #[derive(serde::Serialize)]
    struct Answer<'a> {
        #[serde(flatten)]
        inner: &'a Inner,
        row: i8,
        handle: u32,
        tiles: &'a [u8],
        mean: f64,
        scores: [f64; 2],
        none: Option<f64>,
        state: &'static str,
        stopped: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        skipped: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        depth: Option<Option<i8>>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        pinned: bool,
        count: Count,
        draws: Vec<Draw>,
        leaves: Vec<Weighted>,
        squares: Squares<'a>,
    }

    // a play's result, its variant's name in a field of its own, a variant's
    // fields with another's flattened in
    #[derive(serde::Serialize)]
    #[serde(tag = "result")]
    enum Scored<'a> {
        #[serde(rename = "error")]
        Error { error: String },
        #[serde(rename = "scored")]
        Scored {
            valid: bool,
            #[serde(flatten)]
            inner: &'a Inner,
        },
    }

    // rows written by hand as a list each, null where a square has no value
    struct Squares<'a>(&'a [Option<i32>], usize);

    impl serde::Serialize for Squares<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(self.0.chunks(self.1))
        }
    }

    // a list written by hand an element at a time, refused at a value below 0
    struct Listed<'a>(&'a [i32]);

    impl serde::Serialize for Listed<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeSeq;
            let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
            for &n in self.0 {
                if n < 0 {
                    return Err(serde::ser::Error::custom(format!("{n} is below 0")));
                }
                seq.serialize_element(&Scored::Error {
                    error: n.to_string(),
                })?;
            }
            seq.end()
        }
    }

    // a writer that takes every byte, as the answers' writer does
    struct Kept(Vec<u8>);

    impl std::io::Write for Kept {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // every serde and serde_json feature a page's requests and answers use, on
    // toy
    // types: each field type read and written, null and a field left out, the
    // attributes, enums tagged and untagged, Serialize written by hand, the
    // reads (from_str, from_value) and writes (to_string, to_writer,
    // to_value), Value, and the text of an error
    #[test]
    fn serde_reads_the_toy_requests_and_writes_the_toy_answers() {
        let request = serde_json::json!({
            "rack": [0, 26], "board": [[0, -1], [3, 0]], "lexicon": "x", "count": 3,
            "exchanges": -32768, "scores": [-5, 400], "turn": 255, "zero_turns": 65535,
            "pass": true, "ms": 2.5, "seed": 18446744073709551615u64, "handle": null,
            "square": [1, 14], "made": [0, 32767], "search": {"plies": 2, "most": null},
            "leaves": [{"tiles": [5], "weight": 0.25}], "unseen": [[], [1, 2]],
            "plays": [
                {"action": "exchange", "tiles": []},
                {"action": "play", "down": false, "idx": -2, "word": [0, -3], "bonus": 5,
                 "score": 99}
            ],
            "pick": {"id": 7}, "ignored": [1]
        });
        let text = request.to_string();
        let read = serde_json::from_str::<Request>(&text).unwrap();
        assert_eq!(
            (read.rack, read.board_tiles),
            (vec![0, 26], vec![vec![0, -1], vec![3, 0]])
        );
        assert_eq!(
            (read.lexicon.as_str(), read.count, read.exchanges),
            ("x", 3, i16::MIN)
        );
        assert_eq!(
            (read.scores, read.turn, read.zero_turns),
            (vec![-5, 400], 255, 65535)
        );
        assert!(read.pass);
        assert_eq!(read.ms, 2.5);
        // a u64 past 2^53 reads exactly
        assert_eq!((read.seed, read.handle), (Some(u64::MAX), None));
        assert_eq!(
            (read.square, read.made),
            (Some([1, 14]), Some([0, i16::MAX]))
        );
        let search = read.search.unwrap();
        assert_eq!((search.plies, search.most), (2, None));
        assert_eq!(read.kept.len(), 1);
        assert_eq!(
            (read.kept[0].tiles.as_slice(), read.kept[0].weight),
            (&[5][..], 0.25)
        );
        assert_eq!(read.unseen, [vec![], vec![1, 2]]);
        assert!(matches!(&read.plays[0], Play::Exchange { tiles } if tiles.is_empty()));
        let Play::Place {
            down,
            idx,
            word,
            bonus,
        } = &read.plays[1]
        else {
            panic!("not a place");
        };
        assert!(!down && *idx == -2 && word[..] == [0, -3] && *bonus == 5);
        assert!(matches!(read.pick, Pick::Id { id: 7 }));
        // the other forms of an untagged enum, in its order
        let pick = |json: serde_json::Value| serde_json::from_value::<Pick>(json).unwrap();
        assert!(matches!(pick(serde_json::json!(4)), Pick::Index(4)));
        let play = pick(serde_json::json!({"action": "exchange", "tiles": [1]}));
        assert!(matches!(play, Pick::Play(Play::Exchange { .. })));
        assert!(serde_json::from_value::<Pick>(serde_json::json!("x")).is_err());
        // kept under its own name too, and a refusal of each kind, with its
        // text
        let renamed = text.replace("\"leaves\"", "\"kept\"");
        assert_eq!(
            serde_json::from_str::<Request>(&renamed)
                .unwrap()
                .kept
                .len(),
            1
        );
        let refused = |text: String| match serde_json::from_str::<Request>(&text) {
            Ok(_) => panic!("read"),
            Err(e) => e,
        };
        let missing = refused(text.replace("\"handle\":null,", ""));
        assert!(missing.is_data());
        assert!(
            missing
                .to_string()
                .starts_with("missing field `handle` at line 1 column "),
            "{missing}"
        );
        assert!(
            format!("{missing:?}")
                .starts_with("Error(\"missing field `handle`\", line: 1, column: "),
            "{missing:?}"
        );
        assert!(refused(text.replace("-32768", "-32769")).is_data());
        assert!(refused(text.replace("\"turn\":255", "\"turn\":256")).is_data());
        assert!(refused(text.replace("\"idx\":-2", "\"idx\":\"-2\"")).is_data());
        assert!(refused(text.replace("\"action\":\"play\"", "\"action\":\"pass\"")).is_data());
        assert!(refused(text[..text.len() - 1].to_string()).is_eof());
        assert!(refused(text.replace("[1,14]", "[1]")).is_data());

        // a change: left out, null, a value; an Option of its own left out
        let change = |json: &str| serde_json::from_str::<Change>(json).unwrap();
        assert_eq!(change("{}").plies, None);
        assert_eq!(change(r#"{"plies":null}"#).plies, Some(None));
        assert_eq!(change(r#"{"plies":3}"#).plies, Some(Some(3)));
        assert_eq!(change(r#"{"known":[1]}"#).known, Some(vec![1]));
        assert_eq!(change(r#"{"known":null}"#).known, None);

        // a field of the request read by hand from a Value
        let value = serde_json::from_str::<serde_json::Value>(&text).unwrap();
        assert!(value.get("nope").is_none());
        let rack =
            serde_json::from_value::<Vec<usize>>(value.get("rack").unwrap().clone()).unwrap();
        assert_eq!(rack, [0, 26]);
        let none = serde_json::from_value::<Option<usize>>(value["handle"].clone()).unwrap();
        assert_eq!(none, None);
        assert_eq!(value["ms"].as_f64(), Some(2.5));
        assert!(serde_json::from_value::<usize>(value["lexicon"].clone()).is_err());

        let inner = Inner {
            n: (1 << 53) + 1,
            pair: [0, 9],
        };
        let squares = [Some(-1), None, None, Some(2)];
        let answer = |mean: f64, count: Count| Answer {
            inner: &inner,
            row: -1,
            handle: u32::MAX,
            tiles: &[1, 2],
            mean,
            scores: [1.5, f64::NEG_INFINITY],
            none: None,
            state: "open",
            stopped: None,
            skipped: None,
            depth: Some(None),
            pinned: false,
            count,
            draws: vec![Draw {
                tiles: vec![1],
                drawn: vec![Draw {
                    tiles: vec![],
                    drawn: vec![],
                }],
            }],
            leaves: vec![Weighted {
                tiles: vec![],
                weight: 1.0,
            }],
            squares: Squares(&squares, 2),
        };
        let written = serde_json::to_string(&answer(0.5, Count::Exact(u128::MAX))).unwrap();
        assert_eq!(
            written,
            concat!(
                r#"{"n":9007199254740993,"pair":[0,9],"row":-1,"handle":4294967295,"#,
                r#""tiles":[1,2],"mean":0.5,"scores":[1.5,null],"none":null,"state":"open","#,
                r#""stopped":null,"depth":null,"count":340282366920938463463374607431768211455,"#,
                r#""draws":[{"tiles":[1],"drawn":[{"tiles":[]}]}],"#,
                r#""leaves":[{"tiles":[],"weight":1.0}],"squares":[[-1,null],[null,2]]}"#
            )
        );
        // NaN and the infinities written as null; a float count as a float
        let nan = serde_json::to_value(answer(f64::NAN, Count::Float(1e30))).unwrap();
        assert_eq!(nan["mean"], serde_json::Value::Null);
        assert_eq!(nan["count"].as_f64(), Some(1e30));
        let mut kept = Kept(Vec::new());
        serde_json::to_writer(&mut kept, &answer(0.5, Count::Exact(u128::MAX))).unwrap();
        assert_eq!(kept.0, written.as_bytes());
        // the others' fields
        let mut pinned = answer(0.5, Count::Exact(0));
        (pinned.pinned, pinned.skipped, pinned.depth) = (true, Some(1.0), Some(Some(-2)));
        pinned.stopped = Some("time");
        let pinned = serde_json::to_value(pinned).unwrap();
        assert_eq!(
            (pinned["pinned"].as_bool(), pinned["skipped"].as_f64()),
            (Some(true), Some(1.0))
        );
        assert_eq!(
            (pinned["depth"].as_i64(), pinned["stopped"].as_str()),
            (Some(-2), Some("time"))
        );

        let scored = [
            Scored::Error {
                error: "bad".into(),
            },
            Scored::Scored {
                valid: true,
                inner: &inner,
            },
        ];
        assert_eq!(
            serde_json::to_string(&scored).unwrap(),
            concat!(
                r#"[{"result":"error","error":"bad"},"#,
                r#"{"result":"scored","valid":true,"n":9007199254740993,"pair":[0,9]}]"#
            )
        );
        assert_eq!(
            serde_json::to_string(&Listed(&[1, 2])).unwrap(),
            r#"[{"result":"error","error":"1"},{"result":"error","error":"2"}]"#
        );
        let refused = serde_json::to_string(&Listed(&[1, -2])).err().unwrap();
        assert_eq!(refused.to_string(), "-2 is below 0");
        assert_eq!(
            serde_json::from_str::<Weighted>(
                &serde_json::to_string(&answer(0.5, Count::Float(0.0)).leaves[0]).unwrap()
            )
            .unwrap()
            .weight,
            1.0
        );
    }
}

mod rand_toy {
    use rand::seq::{IndexedRandom as _, SliceRandom as _};
    use rand::{Rng as _, RngExt as _, SeedableRng as _, TryRng as _};

    type Xoshiro = rand_xoshiro::Xoshiro256PlusPlus;
    type ChaCha = rand::rngs::ChaCha20Rng;

    // the seed 00 01 02 ... 1f, a whole seed of each generator
    fn counting() -> [u8; 32] {
        std::array::from_fn(|i| i as u8)
    }

    // every rand feature the crate uses: each generator it seeds (xoshiro and
    // ChaCha), from a u64 and from its whole seed, drawing what it drew
    // before, so that a seed typed again plays the same; ChaCha's streams, its
    // position, and its state copied; xoshiro cloned; the system's generator;
    // a generator behind dyn; and each way the crate draws
    #[test]
    fn rand_draws_what_each_seed_drew_before() {
        // both seed forms of both generators, each seed the whole width
        let seed = <Xoshiro as rand::SeedableRng>::Seed::default();
        assert_eq!(seed.as_ref().len(), 32);
        let seed = <ChaCha as rand::SeedableRng>::Seed::default();
        assert_eq!(seed.as_ref().len(), 32);
        assert_eq!(Xoshiro::seed_from_u64(42).next_u64(), 15021278609987233951);
        assert_eq!(
            Xoshiro::from_seed(counting()).next_u64(),
            1663256601371677457
        );
        assert_eq!(ChaCha::seed_from_u64(42).next_u64(), 9482535800248027256);
        assert_eq!(
            ChaCha::from_seed(counting()).next_u64(),
            7645359380336737593
        );

        // ChaCha's numbered streams, and where it is in one, set and read
        let mut chacha = ChaCha::seed_from_u64(42);
        chacha.set_stream(3);
        assert_eq!(chacha.next_u64(), 13888388868697413957);
        let (seed, stream, word_pos) = (
            chacha.get_seed(),
            chacha.get_stream(),
            chacha.get_word_pos(),
        );
        assert_eq!((stream, word_pos), (3, 2));
        let next = chacha.next_u64();
        let mut again = ChaCha::from_seed(seed);
        again.set_stream(stream);
        again.set_word_pos(word_pos);
        assert_eq!(again.next_u64(), next);
        // a copy of its state draws what it draws
        let mut copy = ChaCha::deserialize_state(&chacha.serialize_state());
        assert_eq!(copy.next_u64(), chacha.next_u64());
        let mut xoshiro = Xoshiro::seed_from_u64(42);
        let mut clone = xoshiro.clone();
        assert_eq!(clone.next_u64(), xoshiro.next_u64());

        // seeded from the system's generator, or its bytes drawn, the
        // generator held behind dyn
        let mut bytes = [0u8; 32];
        rand::rngs::SysRng.try_fill_bytes(&mut bytes).unwrap();
        assert!(Xoshiro::try_from_rng(&mut rand::rngs::SysRng).is_ok());
        let mut held: Box<dyn rand::Rng> =
            Box::new(ChaCha::try_from_rng(&mut rand::rngs::SysRng).unwrap());
        let _ = held.next_u64();

        // each way the crate draws, from one seed, in order
        let mut rng = Xoshiro::seed_from_u64(7);
        assert_eq!(rng.random_range(0..10usize), 0);
        assert_eq!(rng.random_range(1..=5u8), 1);
        assert_eq!(rng.random_range(0..200i32), 143);
        assert_eq!(rng.random_range(0.0..2.5), 1.0680245482287631);
        assert_eq!(rng.random::<f64>(), 0.9636595218812296);
        assert_eq!(rng.random::<u8>(), 98);
        let mut tiles = [1, 2, 3, 4, 5, 6, 7];
        tiles.shuffle(&mut rng);
        assert_eq!(tiles, [7, 4, 5, 3, 1, 6, 2]);
        assert_eq!(tiles.partial_shuffle(&mut rng, 2).0, [1, 2]);
        assert_eq!(tiles, [7, 4, 5, 3, 6, 1, 2]);
        assert_eq!(b"abcdefgh".choose(&mut rng), Some(&b'h'));
    }
}

mod csv_toy {
    // a writer that refuses every byte, so that a flush fails
    struct Full;

    impl std::io::Write for Full {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("full"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // every csv feature the crate uses: a reader with no header, flexible or
    // not, read a record at a time into one StringRecord, its fields and where
    // it starts; a writer of tuples (serialize), of fields one by one ending a
    // record, and of a record read, flexible or not; flush, and into_inner
    // with its error
    #[test]
    fn csv_reads_and_writes_the_toy_records() {
        // records of differing lengths, a quoted field, a blank line skipped
        // (where the record after it starts, as position says)
        let text = "QI,1.5\n\"A,B\",2,extra\n\nZA,-3\n";
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(text.as_bytes());
        let mut record = csv::StringRecord::new();
        let mut read = Vec::new();
        while reader.read_record(&mut record).unwrap() {
            let fields = record.iter().map(String::from).collect::<Vec<_>>();
            read.push((fields, record.position().map(|at| at.byte())));
        }
        assert_eq!(
            read,
            [
                (vec!["QI".to_string(), "1.5".to_string()], Some(0)),
                (vec!["A,B".into(), "2".into(), "extra".into()], Some(7)),
                (vec!["ZA".into(), "-3".into()], Some(21)),
            ]
        );
        // the end leaves the record empty; a record read again, its fields
        assert_eq!(record.len(), 0);
        let mut again = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader(text.as_bytes());
        assert!(again.read_record(&mut record).unwrap());
        assert_eq!(
            (record.len(), &record[0], record.get(1)),
            (2, "QI", Some("1.5"))
        );
        assert_eq!((record.get(2), record.as_slice()), (None, "QI1.5"));
        // not flexible: a record of another length is refused
        let mut strict = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader("a,b\nc\n".as_bytes());
        assert!(strict.read_record(&mut csv::StringRecord::new()).unwrap());
        assert!(strict.read_record(&mut csv::StringRecord::new()).is_err());

        // tuples, a nested one flattened, every field type the crate writes
        let mut out = csv::Writer::from_writer(Vec::new());
        out.serialize(("", 1.5, 3u64)).unwrap();
        out.serialize(((&"QI", 2usize), 4u32)).unwrap();
        out.serialize((&"r".to_string(), f64::NAN, 0.1f64)).unwrap();
        out.serialize(("a,b", "q\"t", -5i32)).unwrap();
        out.flush().unwrap();
        let written = String::from_utf8(out.into_inner().unwrap()).unwrap();
        assert_eq!(
            written,
            ",1.5,3\nQI,2,4\nr,NaN,0.1\n\"a,b\",\"q\"\"t\",-5\n"
        );
        // fields one by one, a record ended with none, then a record read
        let mut out = csv::WriterBuilder::new()
            .flexible(true)
            .from_writer(Vec::new());
        out.write_field(b"1").unwrap();
        out.write_field("2:3").unwrap();
        out.write_record(None::<&[u8]>).unwrap();
        out.write_record(&record).unwrap();
        assert_eq!(out.into_inner().unwrap(), b"1,2:3\nQI,1.5\n");
        // not flexible: a record of another length is refused
        let mut strict = csv::Writer::from_writer(Vec::new());
        strict.write_record(["a", "b"]).unwrap();
        assert!(strict.write_record(["c"]).is_err());
        // a flush refused by the writer under it, its error taken back
        let mut out = csv::Writer::from_writer(Full);
        out.serialize(("x", 1)).unwrap();
        let refused = out.into_inner().map_err(|e| e.into_error()).err().unwrap();
        assert_eq!(refused.to_string(), "full");
    }
}

mod ryu_toy {
    // a float's shortest text, for either width, as the crate writes values
    fn text<F: ryu::Float>(value: F) -> String {
        let mut buffer = ryu::Buffer::new();
        buffer.format(value).to_string()
    }

    // ryu writes each float, f32 and f64, as its shortest text, exponents as e
    // and its digits, a whole one with .0, and NaN and the infinities by name
    #[test]
    fn ryu_writes_the_toy_floats() {
        assert_eq!(text(0.1f64), "0.1");
        assert_eq!(text(1.0f64), "1.0");
        assert_eq!(text(-25.25f64), "-25.25");
        assert_eq!(text(8.34465e-7f64), "8.34465e-7");
        assert_eq!(text(1.0e21), "1e21");
        assert_eq!(text(0.1f32), "0.1");
        assert_eq!(text(8.34465e-7f32), "8.34465e-7");
        assert_eq!(text(-0.0f32), "-0.0");
        assert_eq!(text(f64::NAN), "NaN");
        assert_eq!(text(f64::INFINITY), "inf");
        assert_eq!(text(f32::NEG_INFINITY), "-inf");
    }
}
