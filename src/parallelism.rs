// Copyright (C) 2020-2026 Andy Kurnia.

use super::error;

// up to this many threads started, fewer where the system gives no more; none
// at all is the error
#[inline]
pub fn start<'s, T>(
    threads: usize,
    mut start_one: impl FnMut() -> std::io::Result<std::thread::ScopedJoinHandle<'s, T>>,
) -> std::io::Result<Vec<std::thread::ScopedJoinHandle<'s, T>>> {
    let mut handles = Vec::new();
    while handles.len() < threads {
        match start_one() {
            Ok(handle) => handles.push(handle),
            Err(e) if handles.is_empty() => return Err(e),
            Err(_) => break,
        }
    }
    Ok(handles)
}

// what the threads made, in their order, all of them joined; else the first
// error
#[inline]
pub fn joined<T>(
    handles: Vec<std::thread::ScopedJoinHandle<'_, error::Returns<T>>>,
) -> error::Returns<Vec<T>> {
    let made = (handles.into_iter())
        .map(|handle| handle.join())
        .collect::<Vec<_>>();
    (made.into_iter())
        .map(|made| made.unwrap_or_else(|_| Err("a thread panicked".into())))
        .collect()
}

// the job on a thread of its own, or given back where the system starts none
#[inline]
fn start_job<'s, T: Send + 's, F: FnOnce() -> T + Send + 's>(
    s: &'s std::thread::Scope<'s, '_>,
    job: F,
) -> Result<std::thread::ScopedJoinHandle<'s, Option<T>>, Option<F>> {
    let slot = std::sync::Arc::new(std::sync::Mutex::new(Some(job)));
    let taken = std::sync::Arc::clone(&slot);
    let take = |slot: &std::sync::Mutex<Option<F>>| slot.lock().ok().and_then(|mut job| job.take());
    std::thread::Builder::new()
        .spawn_scoped(s, move || take(&taken).map(|job| job()))
        .map_err(|_| take(&slot))
}

// what the jobs make, in their order, a thread each but the last, which is run
// here, as are those the system gives no thread; else the first error, a panic
// one too. What a job that panics was writing is not to be read again
#[inline]
pub fn run_all<T: Send, F: FnOnce() -> error::Returns<T> + Send>(
    jobs: impl Iterator<Item = F>,
) -> error::Returns<Vec<T>> {
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut here = Vec::new();
        let mut jobs = jobs.peekable();
        while let Some(job) = jobs.next() {
            if !here.is_empty() || jobs.peek().is_none() {
                here.push(job);
                continue;
            }
            match start_job(s, job) {
                Ok(handle) => handles.push(handle),
                Err(job) => here.extend(job),
            }
        }
        let panicked = || Err("a thread panicked".into());
        let here = (here.into_iter())
            .map(|job| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                    .unwrap_or_else(|_| panicked())
            })
            .collect::<Vec<_>>();
        let made = (handles.into_iter())
            .map(|handle| match handle.join() {
                Ok(Some(made)) => made,
                _ => panicked(),
            })
            .collect::<Vec<_>>();
        made.into_iter().chain(here).collect()
    })
}

// the jobs run as run_all runs them
#[inline]
pub(crate) fn fill_all<F: FnOnce() + Send>(jobs: impl Iterator<Item = F>) -> error::Returns<()> {
    run_all(jobs.map(|job| {
        move || {
            job();
            Ok(())
        }
    }))?;
    Ok(())
}

// the numbers from next up to end, each claimed by one thread; a thread that
// ends with some unclaimed has failed, and leaves the others none
pub struct Claims<'a> {
    pub next: &'a std::sync::atomic::AtomicU64,
    pub end: u64,
}

impl Claims<'_> {
    #[inline(always)]
    pub fn next(&self) -> Option<u64> {
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        (self.next)
            .try_update(relaxed, relaxed, |i| (i < self.end).then(|| i + 1))
            .ok()
    }
}

impl Drop for Claims<'_> {
    fn drop(&mut self) {
        (self.next).fetch_max(self.end, std::sync::atomic::Ordering::Relaxed);
    }
}

// how many threads to run at once by default: one a logical processor, or 1
// when that count cannot be had. That is std's count, except on Windows, where
// std counts one processor group's logical processors, 64 at most; there it is
// the active processors of the groups this program's threads may run in, which
// since Windows 11 and Windows Server 2022 is every group by default, and on
// an older Windows the one group it started in.
#[inline]
pub fn available() -> usize {
    #[cfg(windows)]
    if let Some(n) = in_its_groups() {
        return n;
    }
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

// the help of every --threads
pub const THREADS_HELP: &str =
    "worker threads: N of them, 0 every core, -N every core less N [default: every core]";

// the worker threads a --threads value is: N of them, 0 every core, -N every
// core less N (at least 1)
#[inline]
pub fn requested(n: i64) -> usize {
    let all = available();
    match n.signum() {
        1 => n.unsigned_abs() as usize,
        0 => all,
        _ => all.saturating_sub(n.unsigned_abs() as usize).max(1),
    }
}

// the active processors of the groups this program's threads may run in, or
// None when Windows will not say, as under Wine
#[cfg(windows)]
fn in_its_groups() -> Option<usize> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        // this process, as a handle that needs no closing
        safe fn GetCurrentProcess() -> *mut c_void;
        // the most processor groups the system can have
        safe fn GetMaximumProcessorGroupCount() -> u16;
        // the groups a process's threads may run in; 0 on failure
        fn GetProcessGroupAffinity(
            process: *mut c_void,
            group_count: *mut u16,
            group_array: *mut u16,
        ) -> i32;
        // the active processors in a group; 0 on failure
        safe fn GetActiveProcessorCount(group_number: u16) -> u32;
    }
    let mut group_count = GetMaximumProcessorGroupCount();
    let mut groups = vec![0u16; usize::from(group_count)];
    // group_count says how many groups fit, and then how many were put there
    // safety: GetCurrentProcess's handle needs no closing; group_count is a
    // live u16, and groups holds group_count u16s, as many as the call may
    // write.
    let found = unsafe {
        GetProcessGroupAffinity(GetCurrentProcess(), &mut group_count, groups.as_mut_ptr())
    };
    if found == 0 {
        return None;
    }
    let n = groups
        .get(..usize::from(group_count))?
        .iter()
        .map(|&group| GetActiveProcessorCount(group) as usize)
        .sum();
    (n != 0).then_some(n)
}

#[cfg(test)]
mod tests {
    // a job that panics is an error wherever it runs, and leaves no other to
    // wait for what it claims
    #[test]
    #[inline]
    fn a_job_that_panics_is_an_error() {
        for (jobs, bad) in [(1, 0), (4, 0), (4, 1), (4, 3)] {
            let next = &std::sync::atomic::AtomicU64::new(0);
            let made = super::run_all((0..jobs).map(|job| {
                move || {
                    let claims = super::Claims { next, end: 1000 };
                    assert_ne!(job, bad);
                    while claims.next().is_some() {}
                    Ok(job)
                }
            }));
            assert_eq!(made.unwrap_err().to_string(), "a thread panicked");
            let filled = super::fill_all((0..jobs).map(|job| move || assert_ne!(job, bad)));
            assert_eq!(filled.unwrap_err().to_string(), "a thread panicked");
        }
        assert_eq!(
            super::run_all((0..4).map(|job| move || Ok(job))).unwrap(),
            [0, 1, 2, 3]
        );
    }

    #[test]
    #[inline]
    fn every_processor_std_counts_is_counted() {
        let std_count = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        assert!(super::available() >= std_count);
    }

    // Wine does not implement GetProcessGroupAffinity, so this fails there
    #[cfg(windows)]
    #[test]
    #[inline]
    fn windows_says_which_groups_its_threads_may_run_in() {
        assert!(super::in_its_groups().is_some());
    }
}
