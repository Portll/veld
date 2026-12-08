//! Spaces out the full index saves that follow backlog drains.
//!
//! A drain that indexed a handful of vectors used to rewrite the whole index: 3.2 GB every ten
//! minutes for one to six vectors (2026-12-03). Drained vectors are counted here and saved
//! together once the interval has passed. A crash in between loses no memory: the startup
//! repair indexes whatever is stored and missing from the saved index.

use parking_lot::Mutex;
use std::time::{Duration, Instant};

const INTERVAL_ENV: &str = "VELD_EMBED_BACKLOG_SAVE_INTERVAL_SECS";
const DEFAULT_INTERVAL_SECS: u64 = 3600;

pub(crate) struct SaveThrottle {
    min_interval: Duration,
    state: Mutex<State>,
}

struct State {
    unsaved: usize,
    last_saved: Instant,
}

impl SaveThrottle {
    pub(crate) fn new(min_interval: Duration, now: Instant) -> Self {
        Self {
            min_interval,
            state: Mutex::new(State {
                unsaved: 0,
                last_saved: now,
            }),
        }
    }

    /// Interval from `VELD_EMBED_BACKLOG_SAVE_INTERVAL_SECS` (default 3600; 0 saves after
    /// every drain that indexed something).
    pub(crate) fn from_env() -> Self {
        let secs = std::env::var(INTERVAL_ENV)
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_INTERVAL_SECS);
        Self::new(Duration::from_secs(secs), Instant::now())
    }

    /// Counts `drained` more unsaved vectors and says whether a save is due.
    pub(crate) fn due(&self, drained: usize, now: Instant) -> bool {
        let mut state = self.state.lock();
        state.unsaved += drained;
        state.unsaved > 0 && now.duration_since(state.last_saved) >= self.min_interval
    }

    pub(crate) fn saved(&self, now: Instant) {
        let mut state = self.state.lock();
        state.unsaved = 0;
        state.last_saved = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: Duration = Duration::from_secs(3600);

    #[test]
    fn nothing_drained_is_never_due() {
        let start = Instant::now();
        let throttle = SaveThrottle::new(HOUR, start);
        assert!(!throttle.due(0, start + 2 * HOUR));
    }

    #[test]
    fn a_drain_inside_the_interval_waits_and_is_saved_by_a_later_tick() {
        let start = Instant::now();
        let throttle = SaveThrottle::new(HOUR, start);
        assert!(!throttle.due(3, start + Duration::from_secs(600)));
        assert!(
            throttle.due(0, start + HOUR),
            "an idle tick saves what an earlier drain left"
        );
    }

    #[test]
    fn a_save_starts_the_interval_again() {
        let start = Instant::now();
        let throttle = SaveThrottle::new(HOUR, start);
        assert!(throttle.due(1, start + HOUR));
        throttle.saved(start + HOUR);
        assert!(
            !throttle.due(0, start + 3 * HOUR),
            "nothing is left unsaved"
        );
        assert!(!throttle.due(1, start + HOUR + Duration::from_secs(60)));
        assert!(throttle.due(0, start + 2 * HOUR));
    }

    #[test]
    fn a_zero_interval_saves_after_every_drain() {
        let start = Instant::now();
        let throttle = SaveThrottle::new(Duration::ZERO, start);
        assert!(throttle.due(1, start));
        throttle.saved(start);
        assert!(!throttle.due(0, start));
    }
}
