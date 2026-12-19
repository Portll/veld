//! Keeps an index's writers off its lock while a save reads it.
//!
//! parking_lot's `RwLock` is fair: a writer parked behind a save's read lock turns every later
//! reader away until the save ends (40 to 310 s for a 3.2 GB index, 2026-12-03). A save holds
//! the gate for as long as it reads, and every writer takes the gate before the write lock, so
//! a writer that arrives during a save waits at the gate and searches read on.

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockWriteGuard};

#[derive(Default)]
pub(crate) struct SaveGate(Mutex<()>);

/// A write lock taken through a [`SaveGate`]. Fields drop in order: the lock, then the gate.
pub(crate) struct GatedWrite<'a, T> {
    guard: RwLockWriteGuard<'a, T>,
    _gate: MutexGuard<'a, ()>,
}

impl SaveGate {
    pub(crate) fn hold(&self) -> MutexGuard<'_, ()> {
        self.0.lock()
    }

    pub(crate) fn write<'a, T>(&'a self, lock: &'a RwLock<T>) -> GatedWrite<'a, T> {
        let gate = self.0.lock();
        GatedWrite {
            guard: lock.write(),
            _gate: gate,
        }
    }
}

impl<T> std::ops::Deref for GatedWrite<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for GatedWrite<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn a_writer_behind_a_held_gate_leaves_readers_running() {
        let gate = Arc::new(SaveGate::default());
        let value = Arc::new(RwLock::new(0u32));
        let saving = gate.hold();
        let reading = value.read();

        let writer = {
            let (gate, value) = (Arc::clone(&gate), Arc::clone(&value));
            std::thread::spawn(move || *gate.write(&value) += 1)
        };
        std::thread::sleep(Duration::from_millis(100));

        assert!(
            value.try_read_for(Duration::from_secs(5)).is_some(),
            "a reader gets in while the writer waits"
        );
        assert!(!writer.is_finished(), "the writer waits for the save");
        drop(reading);
        drop(saving);
        writer.join().unwrap();
        assert_eq!(*value.read(), 1);
    }
}
