// Copyright (C) 2020-2026 Andy Kurnia.

use std::fmt::Write;

// each input a run has read: its path, its bytes, and its hash.
static INPUT_DIGESTS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

// whether each input is hashed for the run line
static DIGESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub struct DigestArgs {
    no_digest: bool,
}

// --no-digest, as clap reads it
impl clap::FromArgMatches for DigestArgs {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self {
            no_digest: matches.get_flag("no_digest"),
        })
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        self.no_digest = matches.get_flag("no_digest");
        Ok(())
    }
}

impl clap::Args for DigestArgs {
    fn augment_args(cmd: clap::Command) -> clap::Command {
        cmd.arg(
            clap::Arg::new("no_digest")
                .long("no-digest")
                .action(clap::ArgAction::SetTrue)
                .overrides_with("no_digest_twin")
                .help("read inputs without hashing them for the run line"),
        )
        .arg(wolges::twin!(no_digest, "digest"))
    }

    fn augment_args_for_update(cmd: clap::Command) -> clap::Command {
        Self::augment_args(cmd)
    }
}

impl DigestArgs {
    #[inline]
    pub fn apply(&self) {
        DIGESTS.store(!self.no_digest, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
pub fn digests() -> bool {
    DIGESTS.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub fn note_input(
    path: &(impl std::fmt::Debug + ?Sized),
    len: usize,
    digest: Option<&wolges::digest::Digest>,
) {
    let digest = match digest {
        Some(digest) => format!("{path:?}[{len} bytes {:016x}]", digest.finish()),
        None => format!("{path:?}[{len} bytes]"),
    };
    (INPUT_DIGESTS.lock())
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(digest);
}

#[inline]
pub fn read_input<P: AsRef<std::path::Path>>(path: P) -> Result<Vec<u8>, std::io::Error> {
    let path = path.as_ref();
    // the error names the file it could not read
    let bytes = std::fs::read(path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    if digests() {
        let mut digest = wolges::digest::Digest::default();
        digest.write(&bytes);
        note_input(path, bytes.len(), Some(&digest));
    } else {
        note_input(path, bytes.len(), None);
    }
    Ok(bytes)
}

pub fn run_line(args: &[std::ffi::OsString]) -> String {
    let mut line = format!("run: {}", wolges::VERSION);
    for arg in args {
        write!(line, " {arg:?}").ok();
    }
    let digests = (INPUT_DIGESTS.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
    for digest in digests.iter() {
        write!(line, " {digest}").ok();
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_line_names_the_build_and_each_input_read() {
        let line = run_line(&[]);
        assert!(line.starts_with(&format!("run: {}", wolges::VERSION)));
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let bytes = read_input(path).unwrap();
        let line = run_line(&["x".into()]);
        assert!(line.starts_with(&format!("run: {} \"x\"", wolges::VERSION)));
        assert!(line.contains(&format!("{path:?}[{} bytes ", bytes.len())));
    }
}
