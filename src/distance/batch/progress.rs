//! Progress reporting helpers for batch computation.

#[cfg(feature = "progress")]
use indicatif::{ProgressBar, ProgressStyle};

#[cfg(feature = "progress")]
use std::io::{IsTerminal, Write};

#[cfg(feature = "progress")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(feature = "progress")]
use std::sync::Arc;

/// Progress tracker that adapts to the output environment.
///
/// - **TTY (terminal)**: Uses `indicatif::ProgressBar` for interactive progress display.
/// - **Non-TTY (piped/redirected)**: Uses an atomic counter with a monitor thread
///   that prints progress to stderr every 10 seconds.
#[cfg(feature = "progress")]
pub(super) enum ProgressTracker {
    /// Interactive terminal progress bar (indicatif)
    Terminal(ProgressBar),
    /// Non-TTY logging: atomic counter + monitor thread
    Logging {
        counter: Arc<AtomicU64>,
        total: u64,
        stop_flag: Arc<AtomicBool>,
        monitor_handle: Option<std::thread::JoinHandle<()>>,
    },
}

#[cfg(feature = "progress")]
impl ProgressTracker {
    /// Create a new progress tracker.
    ///
    /// Automatically detects whether stdout is a terminal and chooses the
    /// appropriate progress display mode.
    pub(super) fn new(total: u64, label: &str) -> Self {
        if std::io::stderr().is_terminal() {
            let progress_bar = ProgressBar::new(total);
            progress_bar.set_style(
                ProgressStyle::with_template(
                    "{msg}  {bar:40.cyan/blue}  {pos}/{len}  [{elapsed_precise}<{eta_precise}, {per_sec}]"
                )
                .expect("hardcoded progress bar template should be valid")
                .progress_chars("█▉▊▋▌▍▎▏  ")
            );
            progress_bar.set_message(label.to_string());
            Self::Terminal(progress_bar)
        } else {
            let counter = Arc::new(AtomicU64::new(0));
            let stop_flag = Arc::new(AtomicBool::new(false));

            let monitor_counter = Arc::clone(&counter);
            let monitor_stop = Arc::clone(&stop_flag);
            let monitor_label = label.to_string();

            let monitor_handle = std::thread::Builder::new()
                .name("traj-dist-progress".into())
                .spawn(move || {
                    while !monitor_stop.load(Ordering::Relaxed) {
                        std::thread::park_timeout(std::time::Duration::from_secs(10));
                        if monitor_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let current = monitor_counter.load(Ordering::Relaxed);
                        let percentage = if total > 0 {
                            (current as f64 / total as f64) * 100.0
                        } else {
                            0.0
                        };
                        let _ = writeln!(
                            std::io::stderr(),
                            "[progress] {}: {}/{} ({:.1}%)",
                            monitor_label,
                            current,
                            total,
                            percentage
                        );
                    }
                })
                .ok();

            Self::Logging {
                counter,
                total,
                stop_flag,
                monitor_handle,
            }
        }
    }

    /// Increment the progress by `delta` units.
    pub(super) fn inc(&self, delta: u64) {
        match self {
            Self::Terminal(pb) => pb.inc(delta),
            Self::Logging { counter, .. } => {
                counter.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    /// Finish the progress tracker.
    ///
    /// For terminal mode, finishes the progress bar.
    /// For logging mode, signals the monitor thread to stop and joins it,
    /// then prints a final completion message.
    pub(super) fn finish(&mut self) {
        match self {
            Self::Terminal(pb) => pb.finish(),
            Self::Logging {
                counter,
                total,
                stop_flag,
                monitor_handle,
            } => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(handle) = monitor_handle.take() {
                    // Unpark the thread in case it's sleeping
                    handle.thread().unpark();
                    let _ = handle.join();
                }
                let final_count = counter.load(Ordering::Relaxed);
                let _ = writeln!(
                    std::io::stderr(),
                    "[progress] done: {}/{}",
                    final_count,
                    total
                );
            }
        }
    }
}

#[cfg(feature = "progress")]
impl Drop for ProgressTracker {
    fn drop(&mut self) {
        // Safety net for panic / early-exit paths: `finish()` is skipped
        // there, and without this the non-TTY monitor thread would keep
        // waking every 10 seconds and printing forever.
        if let Self::Logging {
            stop_flag,
            monitor_handle,
            ..
        } = self
        {
            stop_flag.store(true, Ordering::Relaxed);
            if let Some(handle) = monitor_handle.take() {
                handle.thread().unpark();
                let _ = handle.join();
            }
        }
    }
}

/// A wrapper for optional progress tracking in parallel contexts.
///
/// This is needed because `ProgressTracker` contains a `JoinHandle` which is
/// not `Sync`. In parallel code, we only need the atomic counter or the
/// indicatif `ProgressBar` (which is `Sync`), so this wrapper extracts the
/// sync-safe parts.
///
/// `Sync` is derived, not asserted. The two payload variants borrow `ProgressBar` and
/// `Arc<AtomicU64>`, both already `Sync`, so an `unsafe impl Sync` here would add no
/// checking: it would only hide the day one of them stopped being `Sync`. The derive
/// re-checks the bound on every build that enables both features, which is also when the
/// parallel kernels below actually share this handle across worker threads.
#[cfg(all(feature = "progress", feature = "parallel"))]
pub(super) enum SyncProgressRef<'a> {
    Terminal(&'a ProgressBar),
    Logging(&'a Arc<AtomicU64>),
}

#[cfg(all(feature = "progress", feature = "parallel"))]
impl SyncProgressRef<'_> {
    pub(super) fn inc(&self, delta: u64) {
        match self {
            Self::Terminal(pb) => pb.inc(delta),
            Self::Logging(counter) => {
                counter.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(all(feature = "progress", feature = "parallel"))]
impl ProgressTracker {
    /// Get a sync-safe reference for use in parallel computation.
    pub(super) fn as_sync_ref(&self) -> SyncProgressRef<'_> {
        match self {
            Self::Terminal(pb) => SyncProgressRef::Terminal(pb),
            Self::Logging { counter, .. } => SyncProgressRef::Logging(counter),
        }
    }
}

/// Warn (once per process, on stderr) when `parallel = true` was requested
/// but this build has no `parallel` feature: the request is silently
/// downgraded to sequential computation. Consumers can check
/// [`crate::PARALLEL_ENABLED`] up front instead.
pub(super) fn warn_if_parallel_ignored(parallel: bool) {
    #[cfg(not(feature = "parallel"))]
    {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        static WARNED: AtomicBool = AtomicBool::new(false);
        if parallel && !WARNED.swap(true, Ordering::Relaxed) {
            let _ = writeln!(
                std::io::stderr(),
                "traj-dist-rs: parallel = true requested but the crate was built \
                 without the `parallel` feature; running sequentially (see \
                 traj_dist_rs::PARALLEL_ENABLED)"
            );
        }
    }
    #[cfg(feature = "parallel")]
    let _ = parallel;
}
