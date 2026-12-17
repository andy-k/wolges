// Copyright (C) 2020-2026 Andy Kurnia.

// every switch (a flag that takes no value) a program takes comes in a pair,
// --thing and --no-thing, the later of the two on a command line winning: the
// twin is declared in the attribute of the struct or variant that holds the
// switch, as #[command(arg(wolges::twin!(lean, "no-lean")))], and the switch
// overrides it, as #[arg(overrides_with = "lean_twin")], so clap builds it
// with the rest and nothing walks the commands at startup. The twin is left
// out of the help, which names each switch once, and the two override each
// other, so a twin given after its switch puts the switch back to its default,
// and the switch's own field is the one value to read.

// the hidden twin of the switch whose id (its field's name) is given, under
// the long name given: --no-thing for --thing, and --thing for --no-thing
#[macro_export]
macro_rules! twin {
    ($id:ident, $long:literal) => {
        ::clap::Arg::new(concat!(stringify!($id), "_twin"))
            .long($long)
            .action(::clap::ArgAction::SetTrue)
            .hide(true)
            .overrides_with(stringify!($id))
    };
}

// the line that ends the help of every command with a switch, which teaches
// the twins the help leaves out, each a switch's name after --no-; a macro so
// that a help ending with lines of its own can concat! it after them
#[macro_export]
macro_rules! twins_help {
    () => {
        "Every switch also takes a --no- form that turns it off, as --no-SWITCH; on a line \
         the later one wins."
    };
}

// the line that ends the help of every command with a switch
pub const TWINS_HELP: &str = twins_help!();

// whether a switch (its id given, and its twin's) is on, where it or its twin
// was given on the line, the later of them winning; none where neither was, so
// that one declaration tells on, off, and not given apart
pub fn switch_given(matches: &clap::ArgMatches, (id, twin): (&str, &str)) -> Option<bool> {
    let given = |id: &str| matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine);
    (given(id) || given(twin)).then(|| matches.get_flag(id))
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    #[derive(clap::Parser)]
    #[command(after_help = super::TWINS_HELP)]
    #[command(arg(twin!(lean, "no-lean")), arg(twin!(no_digest, "digest")))]
    struct Cli {
        #[arg(long)]
        #[arg(overrides_with = "lean_twin")]
        lean: bool,
        #[arg(long)]
        #[arg(overrides_with = "no_digest_twin")]
        no_digest: bool,
        #[command(subcommand)]
        task: Option<Task>,
    }

    #[derive(clap::Subcommand)]
    enum Task {
        #[command(arg(twin!(quiet, "no-quiet")))]
        Run {
            #[arg(long)]
            #[arg(overrides_with = "quiet_twin")]
            quiet: bool,
        },
    }

    #[test]
    fn each_switch_takes_its_twin_and_the_later_of_the_two_wins() {
        <Cli as clap::CommandFactory>::command().debug_assert();
        let cli =
            |args: &[&str]| Cli::try_parse_from(std::iter::once("cli").chain(args.iter().copied()));
        assert!(cli(&["--lean"]).unwrap().lean);
        assert!(!cli(&["--no-lean"]).unwrap().lean);
        assert!(!cli(&["--lean", "--no-lean"]).unwrap().lean);
        assert!(cli(&["--no-lean", "--lean"]).unwrap().lean);
        assert!(!cli(&[]).unwrap().lean);
        // a switch named no-thing takes --thing for its twin
        assert!(cli(&["--no-digest"]).unwrap().no_digest);
        assert!(!cli(&["--no-digest", "--digest"]).unwrap().no_digest);
        assert!(cli(&["--digest", "--no-digest"]).unwrap().no_digest);
        assert!(cli(&["--no-no-digest"]).is_err());
        // a subcommand's switches
        let quiet = |args: &[&str]| match cli(args).unwrap().task {
            Some(Task::Run { quiet }) => quiet,
            None => panic!("no task"),
        };
        assert!(quiet(&["run", "--quiet"]));
        assert!(!quiet(&["run", "--quiet", "--no-quiet"]));
        assert!(quiet(&["run", "--no-quiet", "--quiet"]));
        // the help names each switch once
        let help = <Cli as clap::CommandFactory>::command()
            .render_long_help()
            .to_string();
        assert!(help.contains("--lean") && help.matches("--no-lean").count() == 0);
        assert!(help.ends_with(&format!("{}\n", super::TWINS_HELP)));
    }
}
