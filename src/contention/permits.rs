//! Blocking permit pools for work that runs on blocking threads, such as local ONNX
//! inference. A permit is held for the duration of one call and released on drop.
//!
//! The tokio semaphore in `user_auth::argon2_pool` suits async callers; these callers are
//! already on a blocking thread, where an async acquire would need a runtime handle.

use parking_lot::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct PermitPool {
    name: &'static str,
    capacity: usize,
    in_use: Mutex<usize>,
    released: Condvar,
}

/// One unit of a pool's capacity, given back when dropped.
#[must_use = "the permit is released as soon as it is dropped"]
pub struct Permit<'a> {
    pool: &'a PermitPool,
}

impl PermitPool {
    pub fn new(name: &'static str, capacity: usize) -> Self {
        Self {
            name,
            capacity: capacity.max(1),
            in_use: Mutex::new(0),
            released: Condvar::new(),
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn in_use(&self) -> usize {
        *self.in_use.lock()
    }

    /// A permit if one is free now, without waiting.
    pub fn try_acquire(&self) -> Option<Permit<'_>> {
        let mut in_use = self.in_use.lock();
        if *in_use >= self.capacity {
            return None;
        }
        *in_use += 1;
        self.publish(*in_use);
        Some(Permit { pool: self })
    }

    /// A permit, waiting at most `budget` for one to come free; None when the budget runs out.
    pub fn acquire_within(&self, budget: Duration) -> Option<Permit<'_>> {
        self.acquire_under(budget, || self.capacity)
    }

    /// [`Self::acquire_within`] under a `limit` that may change while the caller waits, such as
    /// one that shrinks while queries run. It is read again at each release and holds at least
    /// one permit.
    pub fn acquire_under(&self, budget: Duration, limit: impl Fn() -> usize) -> Option<Permit<'_>> {
        let full = |in_use: usize| in_use >= limit().clamp(1, self.capacity);
        let started = Instant::now();
        let deadline = started.checked_add(budget);
        let mut in_use = self.in_use.lock();
        while full(*in_use) {
            let timed_out = match deadline {
                Some(deadline) => self.released.wait_until(&mut in_use, deadline).timed_out(),
                None => {
                    self.released.wait(&mut in_use);
                    false
                }
            };
            if timed_out && full(*in_use) {
                drop(in_use);
                self.observe_wait(started, "timeout");
                return None;
            }
        }
        *in_use += 1;
        self.publish(*in_use);
        drop(in_use);
        self.observe_wait(started, "acquired");
        Some(Permit { pool: self })
    }

    /// A permit, waiting as long as it takes.
    pub fn acquire(&self) -> Permit<'_> {
        let started = Instant::now();
        let mut in_use = self.in_use.lock();
        while *in_use >= self.capacity {
            self.released.wait(&mut in_use);
        }
        *in_use += 1;
        self.publish(*in_use);
        drop(in_use);
        self.observe_wait(started, "acquired");
        Permit { pool: self }
    }

    fn release(&self) {
        let mut in_use = self.in_use.lock();
        *in_use = in_use.saturating_sub(1);
        self.publish(*in_use);
        drop(in_use);
        self.released.notify_one();
    }

    fn publish(&self, in_use: usize) {
        crate::metrics::PERMITS_IN_USE
            .with_label_values(&[self.name])
            .set(in_use as i64);
    }

    fn observe_wait(&self, started: Instant, outcome: &str) {
        crate::metrics::PERMIT_WAIT_DURATION
            .with_label_values(&[self.name, outcome])
            .observe(started.elapsed().as_secs_f64());
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.pool.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn capacity_bounds_permits_and_drop_returns_them() {
        let pool = PermitPool::new("test_capacity", 2);
        let a = pool.try_acquire().expect("first");
        let _b = pool.try_acquire().expect("second");
        assert!(pool.try_acquire().is_none());
        assert_eq!(pool.in_use(), 2);
        drop(a);
        assert_eq!(pool.in_use(), 1);
        assert!(pool.try_acquire().is_some());
    }

    #[test]
    fn a_full_pool_times_out_within_its_budget() {
        let pool = PermitPool::new("test_timeout", 1);
        let _held = pool.acquire();
        let started = Instant::now();
        assert!(pool.acquire_within(Duration::from_millis(30)).is_none());
        assert!(started.elapsed() >= Duration::from_millis(30));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn a_waiter_wakes_when_a_permit_is_released() {
        let pool = Arc::new(PermitPool::new("test_wake", 1));
        let held = pool.acquire();
        let waiter = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || pool.acquire_within(Duration::from_secs(5)).is_some())
        };
        std::thread::sleep(Duration::from_millis(20));
        drop(held);
        assert!(waiter.join().expect("waiter"));
    }

    #[test]
    fn a_shrunk_limit_holds_back_permits_the_pool_still_has() {
        let pool = PermitPool::new("test_limit", 2);
        let brief = Duration::from_millis(10);
        let _held = pool.acquire_under(brief, || 1).expect("first");
        assert!(pool.acquire_under(brief, || 1).is_none());
        assert!(pool.acquire_under(brief, || 2).is_some());
        assert!(pool.acquire_under(brief, || 0).is_none());
    }

    #[test]
    fn zero_capacity_is_raised_to_one() {
        assert_eq!(PermitPool::new("test_zero", 0).capacity(), 1);
    }
}
