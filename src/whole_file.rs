// Copyright (C) 2020-2026 Andy Kurnia.

// files written whole: each to a temporary file beside it, then moved into
// place in one step, so that a crash leaves either no file or the whole file
// under its name, never part of one

use super::error;
use std::path::Path;

// write path whole: what write writes to a new temporary file in path's
// directory, named path's name with a suffix no other file has, flushed to the
// disk, then moved to path in one step, and the directory flushed. Unless
// replace, a path that exists is refused (an error of kind AlreadyExists),
// before write runs and again by the move, and left untouched; with replace,
// it is replaced. On any failure the temporary file is removed; a move the
// system refuses is said as the system says it, after the path
pub fn write_whole<T>(
    path: impl AsRef<Path>,
    replace: bool,
    write: impl FnOnce(&mut std::fs::File) -> error::Returns<T>,
) -> error::Returns<T> {
    let target = path.as_ref();
    if !replace && std::fs::symlink_metadata(target).is_ok() {
        return Err(exists(target).into());
    }
    let name = target
        .file_name()
        .ok_or_else(|| format!("{} names no file", target.display()))?;
    let (temp, file) = (0u64..)
        .find_map(|n| {
            let mut temp = name.to_owned();
            temp.push(format!(".{}-{n}.tmp", std::process::id()));
            let temp = target.with_file_name(temp);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
            {
                Ok(file) => Some(Ok((temp, file))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => Some(Err(said(target, e))),
            }
        })
        .ok_or_else(|| format!("{} has no free temporary name", target.display()))??;
    // the file closed at the end of this block, before the move
    let written = {
        let mut file = file;
        write(&mut file).and_then(|made| {
            file.sync_all()?;
            Ok(made)
        })
    };
    let written = written.and_then(|made| {
        move_into_place(&temp, target, replace).map_err(|e| said(target, e))?;
        sync_directory(target)?;
        Ok(made)
    });
    if written.is_err() {
        // the failure is what is said; the temporary file may be gone already,
        // so a failure to remove it is not
        let _ = std::fs::remove_file(&temp);
    }
    written
}

// the error of a path that exists, which a write that does not replace refuses
fn exists(path: &Path) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("{} already exists", path.display()),
    )
}

// an error of the system's about path, said after it, its kind kept
fn said(path: &Path, e: std::io::Error) -> std::io::Error {
    std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))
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
        assert_eq!(refused.to_string(), format!("{path} already exists"));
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
            refused.to_string().starts_with(&format!("{path}: ")),
            "{refused}"
        );
        assert_eq!(kind(&refused), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&path).unwrap(), b"theirs\n");
        assert_eq!(names(&dir), ["out.txt"]);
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
}
