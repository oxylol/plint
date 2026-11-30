//! The gate in front of the voice: `jobs` renders at once, at most `max_waiting` more waiting in
//! line (first come, first served), the rest turned away at once.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub struct Gate {
    jobs: usize,
    max_waiting: usize,
    st: Mutex<State>,
    cv: Condvar,
}

struct State {
    running: usize,
    line: VecDeque<u64>,
    next: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// The line is full.
    Full,
    /// Waited too long in line.
    Timeout,
}

/// A place among the running renders; given back when dropped (a panic included).
pub struct Permit<'a> {
    gate: &'a Gate,
    /// How long it waited in line.
    pub waited: Duration,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.lock();
        st.running -= 1;
        self.gate.cv.notify_all();
    }
}

impl Gate {
    pub fn new(jobs: usize, max_waiting: usize) -> Gate {
        Gate { jobs: jobs.max(1), max_waiting, st: Mutex::new(State { running: 0, line: VecDeque::new(), next: 0 }), cv: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn jobs(&self) -> usize {
        self.jobs
    }
    pub fn max_waiting(&self) -> usize {
        self.max_waiting
    }

    /// (running, waiting) now.
    pub fn snapshot(&self) -> (usize, usize) {
        let st = self.lock();
        (st.running, st.line.len())
    }

    /// Wait for a place, at most `patience`.
    pub fn enter(&self, patience: Duration) -> Result<Permit<'_>, Refused> {
        let t0 = Instant::now();
        let mut st = self.lock();
        if st.running < self.jobs && st.line.is_empty() {
            st.running += 1;
            return Ok(Permit { gate: self, waited: Duration::ZERO });
        }
        if st.line.len() >= self.max_waiting {
            return Err(Refused::Full);
        }
        let me = st.next;
        st.next += 1;
        st.line.push_back(me);
        let deadline = t0 + patience;
        loop {
            if st.running < self.jobs && st.line.front() == Some(&me) {
                st.line.pop_front();
                st.running += 1;
                // the next in line may fit too (several jobs)
                self.cv.notify_all();
                return Ok(Permit { gate: self, waited: t0.elapsed() });
            }
            let now = Instant::now();
            if now >= deadline {
                st.line.retain(|&x| x != me);
                self.cv.notify_all();
                return Err(Refused::Timeout);
            }
            st = self.cv.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn one_runs_four_wait_the_sixth_is_turned_away() {
        let g = Arc::new(Gate::new(1, 4));
        let first = g.enter(Duration::from_secs(1)).unwrap();
        let mut waiters = Vec::new();
        for _ in 0..4 {
            let g = g.clone();
            waiters.push(thread::spawn(move || g.enter(Duration::from_secs(5)).map(|_| ()).is_ok()));
        }
        while g.snapshot().1 < 4 {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(g.enter(Duration::from_secs(1)).err(), Some(Refused::Full));
        drop(first);
        for w in waiters {
            assert!(w.join().unwrap());
        }
        assert_eq!(g.snapshot(), (0, 0));
    }

    #[test]
    fn first_come_first_served() {
        let g = Arc::new(Gate::new(1, 4));
        let first = g.enter(Duration::from_secs(1)).unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut hs = Vec::new();
        for i in 0..4 {
            let (g2, order) = (g.clone(), order.clone());
            hs.push(thread::spawn(move || {
                let _p = g2.enter(Duration::from_secs(5)).unwrap();
                order.lock().unwrap().push(i);
                thread::sleep(Duration::from_millis(10));
            }));
            while g.snapshot().1 < i + 1 {
                thread::sleep(Duration::from_millis(2));
            }
        }
        drop(first);
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_waiter_that_gives_up_leaves_the_line() {
        let g = Gate::new(1, 4);
        let first = g.enter(Duration::from_secs(1)).unwrap();
        assert_eq!(g.enter(Duration::from_millis(30)).err(), Some(Refused::Timeout));
        assert_eq!(g.snapshot(), (1, 0));
        drop(first);
        assert!(g.enter(Duration::from_millis(30)).is_ok());
    }

    #[test]
    fn a_panic_gives_the_place_back() {
        let g = Arc::new(Gate::new(1, 4));
        let g2 = g.clone();
        let r = thread::spawn(move || {
            let _p = g2.enter(Duration::from_secs(1)).unwrap();
            panic!("boom");
        })
        .join();
        assert!(r.is_err());
        assert_eq!(g.snapshot(), (0, 0));
    }
}
