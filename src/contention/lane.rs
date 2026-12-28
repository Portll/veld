//! The lane an embed travels in. A query lane call sits between an agent's turns and has a
//! short deadline; a bulk lane call is ingestion or re-embedding and may wait.
//!
//! The lane is per thread: set it on the thread that makes the embed call. It does not follow
//! work handed to `spawn_blocking`, rayon or another thread.

use std::cell::Cell;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lane {
    Query,
    Bulk,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Query => "query",
            Lane::Bulk => "bulk",
        }
    }
}

thread_local! {
    static CURRENT: Cell<Option<Lane>> = const { Cell::new(None) };
}

/// Run `f` with `lane` as this thread's lane; the previous lane comes back afterwards, also
/// when `f` panics.
pub fn with_lane<R>(lane: Lane, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Lane>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CURRENT.with(|c| c.replace(Some(lane))));
    f()
}

/// The lane `with_lane` set on this thread, if any.
pub fn current() -> Option<Lane> {
    CURRENT.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_nests_and_is_restored() {
        assert_eq!(current(), None);
        with_lane(Lane::Bulk, || {
            assert_eq!(current(), Some(Lane::Bulk));
            with_lane(Lane::Query, || assert_eq!(current(), Some(Lane::Query)));
            assert_eq!(current(), Some(Lane::Bulk));
        });
        assert_eq!(current(), None);
    }

    #[test]
    fn a_panic_restores_the_lane() {
        let caught = std::panic::catch_unwind(|| with_lane(Lane::Query, || panic!("boom")));
        assert!(caught.is_err());
        assert_eq!(current(), None);
    }
}
