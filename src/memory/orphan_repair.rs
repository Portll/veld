//! Whether the orphan repair, which indexes memories stored without a vector, may run.
//!
//! The repair runs at tenant load, in heavy maintenance, and on `POST /api/index/repair`. Each
//! memory it indexes costs an embedding, so on a large tenant it can hold the embedder for a
//! long time. The mode is one value for the whole process: `VELD_ORPHAN_REPAIR` sets it at
//! start and `POST /api/index/repair/mode` changes it while the server runs.

use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// `on`, `off` or `pause`; see [`OrphanRepairMode`]. On by default.
pub const ORPHAN_REPAIR_ENV: &str = "VELD_ORPHAN_REPAIR";

/// How often a paused repair says it is still waiting.
const PAUSED_LOG_EVERY: Duration = Duration::from_secs(60);

/// What the orphan repair may do, one value for the whole process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrphanRepairMode {
    /// Repairs run at tenant load, in heavy maintenance and on request.
    On,
    /// No repair starts on its own, and one that started on its own stops before its next
    /// memory. A requested repair runs.
    Off,
    /// No repair starts, and a running one waits before its next memory until the mode
    /// changes: `on` resumes it, `off` stops it unless it was requested.
    Pause,
}

impl OrphanRepairMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Pause => "pause",
        }
    }

    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Off,
            2 => Self::Pause,
            _ => Self::On,
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            Self::On => 0,
            Self::Off => 1,
            Self::Pause => 2,
        }
    }
}

impl std::fmt::Display for OrphanRepairMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for OrphanRepairMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "pause" => Ok(Self::Pause),
            other => Err(format!(
                "unsupported orphan repair mode '{other}' (expected 'on', 'off' or 'pause')"
            )),
        }
    }
}

/// Who started a repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairTrigger {
    /// Tenant load or heavy maintenance.
    Automatic,
    /// `POST /api/index/repair` or the Python binding.
    Requested,
}

/// What a repair does at the boundary before its next memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    Continue,
    Stop,
}

/// The mode, and the wake-up a paused repair waits on.
pub struct RepairControl {
    mode: AtomicU8,
    lock: Mutex<()>,
    changed: Condvar,
}

impl RepairControl {
    pub fn new(mode: OrphanRepairMode) -> Self {
        Self {
            mode: AtomicU8::new(mode.to_u8()),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    pub fn mode(&self) -> OrphanRepairMode {
        OrphanRepairMode::from_u8(self.mode.load(Ordering::Acquire))
    }

    pub fn set_mode(&self, mode: OrphanRepairMode) {
        self.mode.store(mode.to_u8(), Ordering::Release);
        // Taken so a repair that saw the old mode is waiting by now, and gets the notify.
        let _waiters = self.lock.lock();
        self.changed.notify_all();
    }

    /// Whether a repair may begin now.
    pub fn may_start(&self, trigger: RepairTrigger) -> bool {
        match self.mode() {
            OrphanRepairMode::On => true,
            OrphanRepairMode::Off => trigger == RepairTrigger::Requested,
            OrphanRepairMode::Pause => false,
        }
    }

    /// Called by a running repair before each memory. While the mode is `pause` this blocks;
    /// `before_wait` runs once, before the first wait, for the repair to save its progress.
    pub fn at_boundary(&self, trigger: RepairTrigger, before_wait: impl FnOnce()) -> Boundary {
        let mut before_wait = Some(before_wait);
        let mut paused_at: Option<Instant> = None;
        let mut logged_at = Instant::now();
        loop {
            match self.mode() {
                OrphanRepairMode::On => {
                    if let Some(at) = paused_at {
                        tracing::info!(
                            paused_secs = at.elapsed().as_secs(),
                            "orphan repair resumed"
                        );
                    }
                    return Boundary::Continue;
                }
                OrphanRepairMode::Off if trigger == RepairTrigger::Requested => {
                    return Boundary::Continue
                }
                OrphanRepairMode::Off => return Boundary::Stop,
                OrphanRepairMode::Pause => {
                    if let Some(save) = before_wait.take() {
                        save();
                        tracing::info!(
                            "orphan repair paused; POST /api/index/repair/mode with on or off to continue"
                        );
                        paused_at = Some(Instant::now());
                    }
                    let mut waiting = self.lock.lock();
                    if self.mode() == OrphanRepairMode::Pause {
                        self.changed.wait_for(&mut waiting, PAUSED_LOG_EVERY);
                    }
                    drop(waiting);
                    if logged_at.elapsed() >= PAUSED_LOG_EVERY
                        && self.mode() == OrphanRepairMode::Pause
                    {
                        logged_at = Instant::now();
                        tracing::warn!(
                            paused_secs = paused_at.map_or(0, |at| at.elapsed().as_secs()),
                            "orphan repair still paused; POST /api/index/repair/mode with on or off to continue"
                        );
                    }
                }
            }
        }
    }
}

/// The mode `VELD_ORPHAN_REPAIR` asks for; `on` when it is unset or unreadable.
fn mode_from_env() -> OrphanRepairMode {
    match std::env::var(ORPHAN_REPAIR_ENV) {
        Ok(raw) => raw.parse().unwrap_or_else(|e| {
            tracing::warn!("{ORPHAN_REPAIR_ENV}: {e}; repairing as usual");
            OrphanRepairMode::On
        }),
        Err(_) => OrphanRepairMode::On,
    }
}

static CONTROL: LazyLock<RepairControl> = LazyLock::new(|| RepairControl::new(mode_from_env()));

/// The process's repair control.
pub fn control() -> &'static RepairControl {
    &CONTROL
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    #[test]
    fn modes_parse_and_print_as_their_names() {
        for mode in [
            OrphanRepairMode::On,
            OrphanRepairMode::Off,
            OrphanRepairMode::Pause,
        ] {
            assert_eq!(mode.as_str().parse::<OrphanRepairMode>(), Ok(mode));
            assert_eq!(
                OrphanRepairMode::from_u8(mode.to_u8()),
                mode,
                "{mode} round-trips through the atomic"
            );
        }
        assert_eq!(" PAUSE ".parse(), Ok(OrphanRepairMode::Pause));
        assert!("paused".parse::<OrphanRepairMode>().is_err());
        assert_eq!(
            serde_json::to_value(OrphanRepairMode::Pause).unwrap(),
            serde_json::json!("pause")
        );
    }

    #[test]
    fn off_stops_automatic_repairs_and_lets_requested_ones_run() {
        let control = RepairControl::new(OrphanRepairMode::Off);
        assert!(!control.may_start(RepairTrigger::Automatic));
        assert!(control.may_start(RepairTrigger::Requested));
        assert_eq!(
            control.at_boundary(RepairTrigger::Automatic, || unreachable!()),
            Boundary::Stop
        );
        assert_eq!(
            control.at_boundary(RepairTrigger::Requested, || unreachable!()),
            Boundary::Continue
        );

        control.set_mode(OrphanRepairMode::On);
        assert!(control.may_start(RepairTrigger::Automatic));
        assert_eq!(
            control.at_boundary(RepairTrigger::Automatic, || unreachable!()),
            Boundary::Continue
        );
    }

    #[test]
    fn pause_starts_nothing_and_holds_a_running_repair_until_on() {
        let control = Arc::new(RepairControl::new(OrphanRepairMode::Pause));
        assert!(!control.may_start(RepairTrigger::Automatic));
        assert!(!control.may_start(RepairTrigger::Requested));

        let saved = Arc::new(AtomicBool::new(false));
        let repair = {
            let (control, saved) = (control.clone(), saved.clone());
            std::thread::spawn(move || {
                control.at_boundary(RepairTrigger::Automatic, || {
                    saved.store(true, Ordering::SeqCst)
                })
            })
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !saved.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "the paused repair never saved");
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(!repair.is_finished(), "a paused repair waits");

        control.set_mode(OrphanRepairMode::On);
        assert_eq!(repair.join().unwrap(), Boundary::Continue);
    }

    #[test]
    fn off_releases_a_paused_automatic_repair_as_stopped() {
        let control = Arc::new(RepairControl::new(OrphanRepairMode::Pause));
        let automatic = {
            let control = control.clone();
            std::thread::spawn(move || control.at_boundary(RepairTrigger::Automatic, || {}))
        };
        let requested = {
            let control = control.clone();
            std::thread::spawn(move || control.at_boundary(RepairTrigger::Requested, || {}))
        };
        std::thread::sleep(Duration::from_millis(50));
        assert!(!automatic.is_finished() && !requested.is_finished());

        control.set_mode(OrphanRepairMode::Off);
        assert_eq!(automatic.join().unwrap(), Boundary::Stop);
        assert_eq!(requested.join().unwrap(), Boundary::Continue);
    }
}
