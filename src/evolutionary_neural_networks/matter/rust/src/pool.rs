//! Threads that stay alive between calls. A step makes two short calls, and starting threads takes a large part of each.

use std::hint::spin_loop;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{available_parallelism, Builder};
use std::time::{Duration, Instant};

/// How long an idle helper looks for the next job before it sleeps. Waking a thread can take longer than a call, and
/// the next call of a rollout comes within this time.
const PATIENCE: Duration = Duration::from_millis(2);

/// One batch of worlds. `work` is valid until the job is closed and `helpers` is zero.
struct Job {
    work: *const (dyn Fn(usize) + Sync),
    worlds: usize,
    next: AtomicUsize,
    /// Helpers that may read `work` now.
    helpers: AtomicUsize,
    /// Set when no world is left, so that a late helper stays away and nobody waits for it.
    closed: AtomicBool,
    panicked: AtomicBool,
}

// SAFETY: `work` is `Sync`, and `Pool::run` keeps it alive until the job is closed and every helper has left.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Take worlds until none is left.
    fn help(&self) {
        // SAFETY: the caller is `Pool::run`, or a helper that `Pool::run` waits for.
        let work = unsafe { &*self.work };
        let outcome = catch_unwind(AssertUnwindSafe(|| loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.worlds {
                return;
            }
            work(index);
        }));
        if outcome.is_err() {
            self.panicked.store(true, Ordering::Relaxed);
        }
    }
}

struct Pool {
    /// The number of jobs so far. A helper sees a new job by a new number.
    serial: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    wake: Condvar,
    /// One job runs at a time.
    turn: Mutex<()>,
}

impl Pool {
    fn start() -> Arc<Self> {
        let pool = Arc::new(Self {
            serial: AtomicU64::new(0),
            job: Mutex::new(None),
            wake: Condvar::new(),
            turn: Mutex::new(()),
        });
        for index in 1..available_parallelism().map_or(1, |cores| cores.get()) {
            let pool = pool.clone();
            Builder::new().name(format!("matter-{index}")).spawn(move || pool.serve()).expect("cannot start a thread");
        }
        pool
    }

    /// Wait for the job after number `seen`; return it with its number.
    fn wait(&self, seen: u64) -> (u64, Arc<Job>) {
        let start = Instant::now();
        while self.serial.load(Ordering::Acquire) == seen && start.elapsed() < PATIENCE {
            spin_loop();
        }
        let mut job = self.job.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            let serial = self.serial.load(Ordering::Acquire);
            match &*job {
                Some(job) if serial != seen => return (serial, job.clone()),
                _ => job = self.wake.wait(job).unwrap_or_else(PoisonError::into_inner),
            }
        }
    }

    fn serve(&self) {
        let mut seen = 0;
        loop {
            let (serial, job) = self.wait(seen);
            seen = serial;
            // `run` closes the job and then reads `helpers`, so one of the two threads sees the other.
            job.helpers.fetch_add(1, Ordering::SeqCst);
            if !job.closed.load(Ordering::SeqCst) {
                job.help();
            }
            job.helpers.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn run(&self, worlds: usize, work: &(dyn Fn(usize) + Sync)) {
        let _turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: only the lifetime changes, and the wait below ends after the last use.
        let work: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(work) };
        let job = Arc::new(Job {
            work,
            worlds,
            next: AtomicUsize::new(0),
            helpers: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
        });
        {
            let mut current = self.job.lock().unwrap_or_else(PoisonError::into_inner);
            *current = Some(job.clone());
            self.serial.fetch_add(1, Ordering::Release);
        }
        self.wake.notify_all();
        job.help();
        job.closed.store(true, Ordering::SeqCst);
        while job.helpers.load(Ordering::SeqCst) != 0 {
            spin_loop();
        }
        if job.panicked.load(Ordering::Relaxed) {
            resume_unwind(Box::new("a world panicked"));
        }
    }
}

/// Call `work` one time for each world, on all CPU cores that this process may use. Panic if a call panics.
pub fn share_worlds(worlds: usize, work: impl Fn(usize) + Sync) {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    if worlds == 1 {
        return work(0);
    }
    POOL.get_or_init(Pool::start).run(worlds, &work);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_world_runs_one_time() {
        for worlds in [1, 2, 7, 64] {
            for _ in 0..500 {
                let runs: Vec<AtomicUsize> = (0..worlds).map(|_| AtomicUsize::new(0)).collect();
                share_worlds(worlds, |index| {
                    runs[index].fetch_add(1, Ordering::Relaxed);
                });
                assert!(runs.iter().all(|count| count.load(Ordering::Relaxed) == 1));
            }
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        assert!(catch_unwind(|| share_worlds(8, |index| assert_ne!(index, 3))).is_err());
        share_worlds(8, |_| ());
    }
}
