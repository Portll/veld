//! How many queries are being answered now, so ingestion can hold off while one is. A query's
//! cost is mostly CPU outside the embedder, and one bulk inference can take every core.

use parking_lot::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Queries in flight across every tenant.
pub static QUERIES: QueryGauge = QueryGauge::new();

pub struct QueryGauge {
    in_flight: Mutex<usize>,
    idle: Condvar,
}

/// One query in flight, until dropped.
#[must_use = "the query counts as finished as soon as this is dropped"]
pub struct QueryInFlight<'a>(&'a QueryGauge);

impl QueryGauge {
    pub const fn new() -> Self {
        Self {
            in_flight: Mutex::new(0),
            idle: Condvar::new(),
        }
    }

    pub fn enter(&self) -> QueryInFlight<'_> {
        *self.in_flight.lock() += 1;
        QueryInFlight(self)
    }

    pub fn any(&self) -> bool {
        *self.in_flight.lock() > 0
    }

    /// Wait until no query is in flight, at most `budget`. The bound keeps ingestion moving
    /// under queries that never pause.
    pub fn wait_idle(&self, budget: Duration) {
        let deadline = Instant::now() + budget;
        let mut in_flight = self.in_flight.lock();
        while *in_flight > 0 {
            if self.idle.wait_until(&mut in_flight, deadline).timed_out() {
                return;
            }
        }
    }
}

impl Default for QueryGauge {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for QueryInFlight<'_> {
    fn drop(&mut self) {
        let mut in_flight = self.0.in_flight.lock();
        *in_flight -= 1;
        if *in_flight == 0 {
            self.0.idle.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_ends_when_the_last_query_does() {
        let gauge = QueryGauge::new();
        let first = gauge.enter();
        let last = gauge.enter();
        drop(first);
        assert!(gauge.any());
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                gauge.wait_idle(Duration::from_secs(30));
                gauge.any()
            });
            drop(last);
            assert!(!waiter.join().expect("waiter"));
        });
    }

    #[test]
    fn a_wait_is_bounded_while_queries_keep_coming() {
        let gauge = QueryGauge::new();
        let _query = gauge.enter();
        let started = Instant::now();
        gauge.wait_idle(Duration::from_millis(20));
        assert!(started.elapsed() >= Duration::from_millis(20));
        assert!(gauge.any());
    }
}
