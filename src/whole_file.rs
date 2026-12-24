// Copyright (C) 2020-2026 Andy Kurnia.

// files written whole: each to a temporary file beside it, then moved into
// place in one step, so that a crash leaves either no file or the whole file
// under its name, never part of one

use super::error;
use super::error::ShellWord;
use std::io::Write;
use std::path::Path;

// write path whole: what write writes to a new temporary file in path's
// directory (WholeFile), flushed to the disk, then moved to path in one step.
// Unless replace, a path that exists is refused (an error of kind
// AlreadyExists), before write runs and again by the move, and left untouched;
// with replace, it is replaced. On any failure the temporary file is removed.
// A path that opens as a character device (such as /dev/null) or a pipe is
// written in place, with or without replace
pub fn write_whole<T>(
    path: impl AsRef<Path>,
    replace: bool,
    write: impl FnOnce(&mut std::fs::File) -> error::Returns<T>,
) -> error::Returns<T> {
    let mut whole = WholeFile::create(path, replace)?;
    let made = write(whole.file())?;
    whole.done()?;
    Ok(made)
}

// a file written whole as it is written: to a new temporary file in its
// directory, named its name with a suffix no other file has, then by done
// flushed to the disk and moved into place in one step, and the directory
// flushed; a move the system refuses is said as the system says it, after the
// path. Dropped before done, the temporary file is removed and the path left
// as it was. A path that opens as a character device or a pipe is written in
// place, with no temporary file
pub struct WholeFile {
    temp: Option<std::path::PathBuf>, // none when written in place
    target: std::path::PathBuf,
    replace: bool,
    file: Option<std::fs::File>, // none once done
}

impl WholeFile {
    // a temporary file made for path; unless replace, a path that exists is
    // refused (an error of kind AlreadyExists)
    pub fn create(path: impl AsRef<Path>, replace: bool) -> std::io::Result<Self> {
        let target = path.as_ref();
        if let Some(file) = device(target) {
            return Ok(Self {
                temp: None,
                target: target.to_path_buf(),
                replace,
                file: Some(file),
            });
        }
        if !replace && std::fs::symlink_metadata(target).is_ok() {
            return Err(exists(target));
        }
        let name = target.file_name().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} names no file", ShellWord(target)),
            )
        })?;
        for n in 0u64.. {
            let mut temp = name.to_owned();
            temp.push(format!(".{}-{n}.tmp", std::process::id()));
            let temp = target.with_file_name(temp);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
            {
                Ok(file) => {
                    return Ok(Self {
                        temp: Some(temp),
                        target: target.to_path_buf(),
                        replace,
                        file: Some(file),
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(said(target, e)),
            }
        }
        Err(std::io::Error::other(format!(
            "{} has no free temporary name",
            ShellWord(target)
        )))
    }

    // the temporary file, to write to
    #[inline(always)]
    pub fn file(&mut self) -> &mut std::fs::File {
        self.file
            .as_mut()
            .expect("a whole file is written only till done")
    }

    // what was written flushed to the disk and moved into place, and the
    // directory flushed; on a failure the temporary file is removed. Written
    // in place, there is nothing to move
    pub fn done(mut self) -> std::io::Result<()> {
        let Some(temp) = &self.temp else {
            return Ok(());
        };
        let done = (|| {
            // the file closed before the move, let go as this line ends
            (self.file.take().expect("done once")).sync_all()?;
            let target = &self.target;
            move_into_place(temp, target, self.replace).map_err(|e| said(target, e))?;
            sync_directory(target)
        })();
        if done.is_err() {
            // the failure is what is said; the temporary file may be gone
            // already, so a failure to remove it is not
            let _ = std::fs::remove_file(temp);
        }
        done
    }
}

impl std::io::Write for WholeFile {
    #[inline(always)]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.file().write(buf)
    }

    #[inline(always)]
    fn flush(&mut self) -> std::io::Result<()> {
        self.file().flush()
    }
}

impl Drop for WholeFile {
    // a file not done: its temporary file removed (a failure to remove it is
    // not said, as a drop says nothing)
    fn drop(&mut self) {
        // the file closed (taken and let go) before it is removed
        let open = self.file.take().is_some();
        if open && let Some(temp) = &self.temp {
            let _ = std::fs::remove_file(temp);
        }
    }
}

// where a program writes what it makes: standard output for "-", else a file
// written whole (WholeFile), replacing any file there; done ends it
pub enum Output {
    Stdout(std::io::Stdout),
    File(WholeFile),
}

impl Output {
    pub fn create(path: &str) -> std::io::Result<Self> {
        Ok(match path {
            "-" => Self::Stdout(std::io::stdout()),
            path => Self::File(WholeFile::create(path, true)?),
        })
    }

    // standard output flushed, or the file moved into place (WholeFile::done)
    pub fn done(self) -> std::io::Result<()> {
        match self {
            Self::Stdout(mut stdout) => stdout.flush(),
            Self::File(whole) => whole.done(),
        }
    }
}

impl std::io::Write for Output {
    #[inline(always)]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Stdout(stdout) => stdout.write(buf),
            Self::File(whole) => whole.write(buf),
        }
    }

    #[inline(always)]
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Stdout(stdout) => stdout.flush(),
            Self::File(whole) => whole.flush(),
        }
    }
}

// the bytes of path; the error names the file it could not read
pub fn read_whole(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    let path = path.as_ref();
    std::fs::read(path).map_err(|e| said(path, e))
}

// the error of a path that exists, which a write that does not replace refuses
fn exists(path: &Path) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("{} already exists", ShellWord(path)),
    )
}

// an error of the system's about path, said after it, its kind kept
fn said(path: &Path, e: std::io::Error) -> std::io::Error {
    std::io::Error::new(e.kind(), format!("{}: {e}", ShellWord(path)))
}

// the directory of path flushed to the disk, so that the name moved into it
// stays; where a directory opens as no file (Windows) it is not flushed, the
// move then kept as the system keeps it
fn sync_directory(path: &Path) -> std::io::Result<()> {
    let directory = match path.parent() {
        Some(directory) if !directory.as_os_str().is_empty() => directory,
        _ => Path::new("."),
    };
    if let Ok(directory) = std::fs::File::open(directory) {
        directory.sync_all()?;
    }
    Ok(())
}

// path, if it is there and opens to write (a link followed, nothing made,
// nothing cut), kept when what opened is a character device or a pipe; else
// none, the handle let go untouched
#[cfg(unix)]
fn device(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::FileTypeExt;
    let file = std::fs::OpenOptions::new().write(true).open(path).ok()?;
    let kind = file.metadata().ok()?.file_type();
    (kind.is_char_device() || kind.is_fifo()).then_some(file)
}

// on Windows, where a device such as NUL reads as a file to std, the same by
// what GetFileType says of the opened handle
// https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfiletype
#[cfg(windows)]
fn device(path: &Path) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    // safety: the declaration is the system's own, that of GetFileType in
    // kernel32: a handle, answering a 32-bit word
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileType(file: std::os::windows::io::RawHandle) -> u32;
    }
    const FILE_TYPE_CHAR: u32 = 0x0002;
    const FILE_TYPE_PIPE: u32 = 0x0003;
    let file = std::fs::OpenOptions::new().write(true).open(path).ok()?;
    // safety: the handle is that of file, open until file is let go
    let kind = unsafe { GetFileType(file.as_raw_handle()) };
    matches!(kind, FILE_TYPE_CHAR | FILE_TYPE_PIPE).then_some(file)
}

// elsewhere no device is written in place
#[cfg(not(any(unix, windows)))]
fn device(_path: &Path) -> Option<std::fs::File> {
    None
}

// temp moved to target in one step: with replace, by a rename, which replaces
// target; without, by a rename that refuses a target that exists, or where the
// system has none, by a second name made for temp's file at target (which a
// target that exists refuses) and temp's name then removed
fn move_into_place(temp: &Path, target: &Path, replace: bool) -> std::io::Result<()> {
    if replace {
        return std::fs::rename(temp, target);
    }
    match rename_no_replace(temp, target) {
        Err(e) if no_such_rename(&e) => {
            std::fs::hard_link(temp, target)?;
            std::fs::remove_file(temp)
        }
        moved => moved,
    }
}

// a rename that refuses a target that exists: on Linux renameat2 with
// RENAME_NOREPLACE, which a kernel or a file system may not have
#[cfg(target_os = "linux")]
fn rename_no_replace(temp: &Path, target: &Path) -> std::io::Result<()> {
    let (temp, target) = (c_path(temp)?, c_path(target)?);
    // safety: both are strings that end in a zero byte, which renameat2 only
    // reads
    let done = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            temp.as_ptr(),
            libc::AT_FDCWD,
            target.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if done == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

// whether renameat2 said it has no such rename: the kernel has no renameat2,
// or the file system takes no RENAME_NOREPLACE
#[cfg(target_os = "linux")]
fn no_such_rename(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EINVAL))
}

// on Apple's systems renamex_np with RENAME_EXCL, which a file system may not
// have
#[cfg(target_vendor = "apple")]
fn rename_no_replace(temp: &Path, target: &Path) -> std::io::Result<()> {
    let (temp, target) = (c_path(temp)?, c_path(target)?);
    // safety: both are strings that end in a zero byte, which renamex_np only
    // reads
    let done = unsafe { libc::renamex_np(temp.as_ptr(), target.as_ptr(), libc::RENAME_EXCL) };
    if done == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

// whether renamex_np said the file system has no such rename
#[cfg(target_vendor = "apple")]
fn no_such_rename(e: &std::io::Error) -> bool {
    e.raw_os_error() == Some(libc::ENOTSUP)
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn c_path(path: &Path) -> std::io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    Ok(std::ffi::CString::new(path.as_os_str().as_bytes())?)
}

// on Windows MoveFileExW, without MOVEFILE_REPLACE_EXISTING (no flags), which
// refuses a target that exists
#[cfg(windows)]
fn rename_no_replace(temp: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    // safety: the declaration is the system's own, that of MoveFileExW in
    // kernel32: two pointers to strings of UTF-16 units, each ending in a zero
    // unit, and its flags as a 32-bit word, answering a 32-bit boolean
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let wide = |path: &Path| {
        let wide = path.as_os_str().encode_wide();
        wide.chain(std::iter::once(0)).collect::<Vec<u16>>()
    };
    let (temp, target) = (wide(temp), wide(target));
    // safety: both are strings of UTF-16 units that end in a zero unit, which
    // MoveFileExW only reads
    let done = unsafe { MoveFileExW(temp.as_ptr(), target.as_ptr(), 0) };
    if done != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

// MoveFileExW has its rename always
#[cfg(windows)]
fn no_such_rename(_e: &std::io::Error) -> bool {
    false
}

// elsewhere no such rename: a second name made at target in its place
#[cfg(not(any(target_os = "linux", target_vendor = "apple", windows)))]
fn rename_no_replace(_temp: &Path, _target: &Path) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple", windows)))]
fn no_such_rename(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::Unsupported
}

#[cfg(test)]
mod tests {
    use super::write_whole;
    use crate::error::ShellWord;
    use std::io::Write;

    // a directory of its own for each test, under target, so that what it
    // finds there is what it wrote
    fn dir(test: &str) -> String {
        let dir = format!(
            "{}/target/whole-file-{test}-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // the names of the files in dir, sorted
    fn names(dir: &str) -> Vec<String> {
        let mut names = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        names.sort_unstable();
        names
    }

    // the kind of the system's error a write failed with
    fn kind(failed: &crate::error::BoxAnyError) -> std::io::ErrorKind {
        failed.downcast_ref::<std::io::Error>().unwrap().kind()
    }

    #[test]
    fn a_write_lands_whole_and_leaves_no_temporary_file() {
        let dir = dir("lands");
        let path = format!("{dir}/out.txt");
        write_whole(&path, false, |file| {
            file.write_all(b"one\n")?;
            file.write_all(b"two\n")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"one\ntwo\n");
        assert_eq!(names(&dir), ["out.txt"]);
    }

    #[test]
    fn an_existing_target_is_refused_and_left_untouched() {
        let dir = dir("exists");
        let path = format!("{dir}/out.txt");
        std::fs::write(&path, b"old\n").unwrap();
        let mut ran = false;
        let refused = write_whole(&path, false, |file| {
            ran = true;
            file.write_all(b"new\n")?;
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            refused.to_string(),
            format!("{} already exists", ShellWord(&path))
        );
        assert_eq!(kind(&refused), std::io::ErrorKind::AlreadyExists);
        assert!(!ran);
        assert_eq!(std::fs::read(&path).unwrap(), b"old\n");
        assert_eq!(names(&dir), ["out.txt"]);
    }

    // a target made while the write runs is refused by the move itself, which
    // says why as the system says it
    #[test]
    fn a_target_made_during_the_write_is_refused_by_the_move() {
        let dir = dir("raced");
        let path = format!("{dir}/out.txt");
        let refused = write_whole(&path, false, |file| {
            std::fs::write(&path, b"theirs\n")?;
            file.write_all(b"ours\n")?;
            Ok(())
        })
        .unwrap_err();
        assert!(
            refused
                .to_string()
                .starts_with(&format!("{}: ", ShellWord(&path))),
            "{refused}"
        );
        assert_eq!(kind(&refused), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&path).unwrap(), b"theirs\n");
        assert_eq!(names(&dir), ["out.txt"]);
    }

    #[test]
    fn a_refusal_names_its_path_as_sh_reads_it() {
        let refused = super::WholeFile::create("it's \"a\" $b\n/..", true)
            .err()
            .unwrap();
        assert_eq!(
            refused.to_string(),
            "\"it's \\\"a\\\" \\$b\n/..\" names no file"
        );
    }

    #[test]
    fn a_failed_write_leaves_no_file() {
        let dir = dir("failed");
        let path = format!("{dir}/out.txt");
        let failed = write_whole(&path, false, |file| -> crate::error::Returns<()> {
            file.write_all(b"part\n")?;
            Err("stopped".into())
        });
        assert_eq!(failed.unwrap_err().to_string(), "stopped");
        assert!(names(&dir).is_empty());
    }

    #[test]
    fn replace_replaces_an_existing_target() {
        let dir = dir("replace");
        let path = format!("{dir}/out.txt");
        std::fs::write(&path, b"old\n").unwrap();
        write_whole(&path, true, |file| {
            file.write_all(b"new\n")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new\n");
        assert_eq!(names(&dir), ["out.txt"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_device_is_written_in_place() {
        write_whole("/dev/null", false, |file| {
            file.write_all(b"gone\n")?;
            Ok(())
        })
        .unwrap();
        assert!(!names("/dev").iter().any(|name| name.starts_with("null.")));
    }

    #[cfg(windows)]
    #[test]
    fn nul_is_written_in_place() {
        for path in ["NUL", r"\\.\NUL"] {
            write_whole(path, false, |file| {
                file.write_all(b"gone\n")?;
                Ok(())
            })
            .unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_file_is_refused_and_the_file_left_untouched() {
        let dir = dir("link");
        let (file, link) = (format!("{dir}/file"), format!("{dir}/link"));
        std::fs::write(&file, b"old\n").unwrap();
        std::os::unix::fs::symlink(&file, &link).unwrap();
        let refused = write_whole(&link, false, |out| {
            out.write_all(b"new\n")?;
            Ok(())
        })
        .unwrap_err();
        assert_eq!(kind(&refused), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&file).unwrap(), b"old\n");
        assert_eq!(names(&dir), ["file", "link"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_pipe_is_written_in_place() {
        let dir = dir("pipe");
        let path = format!("{dir}/pipe");
        let c_path = std::ffi::CString::new(path.as_str()).unwrap();
        // safety: a string that ends in a zero byte, which mkfifo only reads
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let reader = {
            let path = path.clone();
            std::thread::spawn(move || std::fs::read(path).unwrap())
        };
        write_whole(&path, false, |file| {
            file.write_all(b"through\n")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(reader.join().unwrap(), b"through\n");
        assert_eq!(names(&dir), ["pipe"]);
    }
}
