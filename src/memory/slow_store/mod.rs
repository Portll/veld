//! SQLite WAL slow store for relational gap queries
//!
//! The knowledge graph in RocksDB is optimized for fast key-value access and
//! spreading activation. But structural analysis — finding open triads, orbit gaps,
//! topological voids — requires relational queries that RocksDB cannot efficiently express.
//!
//! This module provides a SQLite backing store (WAL mode, no locking issues) that
//! mirrors the entity/edge graph and enables:
//! - Gap topology detection via SQL anti-joins and recursive CTEs
//! - Persistent storage of detected gaps and generated thoughts
//! - Multi-scale structural analysis across the knowledge graph
//!
//! Architecture: RocksDB (fast store) → periodic sync → SQLite (slow store, gap analysis)
//!
//! ## Graph mirror rebuild
//!
//! The `entities`/`edges` mirror shares its file with the intent-log
//! projection (`memories`), which writes on every remember inside the
//! tenant's journal mutex. A rebuild runs on its own writer connection, fills
//! `entities_shadow`/`edges_shadow` in transactions of a fraction of a
//! millisecond that yield to a waiting projection write (`mirror_tx`), then
//! swaps the shadow tables in with renames in one tiny transaction. Readers
//! see the old mirror until the swap commits and the new one after, never a
//! half-built one.
//! [`SlowStore::begin_sync`] gates rebuilds: one in flight per store, and
//! none within the caller's TTL of the last one.
//!
//! A rebuild reads the graph through a [`MirrorSource`] a chunk at a time.
//! Between rebuilds, [`MirrorSyncToken::apply_changes`] applies only the rows
//! the graph's change log names; the mirror keeps the [`ChangeCursor`] it
//! reflects. Each directed pair holds its strongest live edge, ties to the
//! lower uuid, so a rebuild and a run of incremental syncs agree.

mod embeddings;
mod mirror_delta;
mod mirror_tx;
mod projection;
mod queries;
mod relational_adapter;
mod scoped;
mod storage;

use mirror_delta::next_step;
pub use mirror_delta::{GraphLookup, MirrorSource};
pub use projection::SqliteProjection;
pub use queries::{EntityCluster, RawDiamondGap, RawOpenTriad, RawStarGap};
pub use relational_adapter::RelationalSlowStoreAdapter;
pub use scoped::ScopedGraph;
pub use storage::{StoredGap, StoredMemoryRow, StoredThought};

use super::gap_topology::GapStore;

use crate::graph_memory::{
    ChangeCursor, EdgeSource, EdgeTier, EntityNode, GraphChanges, LtpStatus, RelationType,
    RelationshipEdge,
};
use crate::keystore::SecretCryptor;
use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use parking_lot::Mutex;
use rusqlite::{
    params, Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior,
};
use std::collections::HashSet;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use uuid::Uuid;

/// How a sync brought the mirror up to the graph.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncMode {
    /// Rebuilt from a full pass over the graph.
    #[default]
    Full,
    /// Only the rows changed since the last sync.
    Incremental,
    /// Nothing changed since the last sync.
    Unchanged,
    /// Another sync was in flight, or the last rebuild is within the TTL.
    Skipped,
}

/// Statistics from a graph → SQLite sync operation
#[derive(Debug, Default)]
pub struct SyncStats {
    pub mode: SyncMode,
    pub entities_upserted: usize,
    pub edges_upserted: usize,
    pub entities_removed: usize,
    pub edges_removed: usize,
    /// Rows a full copy re-read because the graph wrote them during the copy;
    /// `None` when the change log had dropped some of those writes.
    pub changed_during_copy: Option<usize>,
    /// Co-retrieval edges between memories, which the entity mirror leaves out.
    pub edges_between_memories: usize,
    /// Other edges left out because an endpoint is not among the synced entities.
    pub edges_dangling: usize,
    pub duration_ms: u64,
    /// The rebuild did not run because another was in flight; the existing
    /// mirror was left as it is.
    pub skipped: bool,
}

/// Default TTL the gap paths pass to [`SlowStore::begin_sync`]: a mirror
/// rebuilt this recently is served as it is. A rebuild on a large tenant takes
/// minutes, so a shorter default would have the next gap request start another
/// as soon as one finished. Operators change it with `graph_mirror_sync_secs` /
/// `VELD_GRAPH_MIRROR_SYNC_SECS`.
pub const MIRROR_SYNC_TTL: std::time::Duration = std::time::Duration::from_secs(600);

/// Floor for the configured mirror TTL.
pub const MIRROR_SYNC_TTL_MIN: std::time::Duration = std::time::Duration::from_secs(30);

/// Rows per chunk a rebuild takes from in-memory slices.
const MIRROR_CHUNK_ROWS: usize = 512;

/// Changed rows read from the graph per incremental-sync step.
const DELTA_CHUNK_ROWS: usize = 128;

/// WAL size SQLite truncates back to after a checkpoint resets the log, so a
/// rebuild's burst of pages does not leave a permanently huge `-wal` file.
const WAL_SIZE_LIMIT_BYTES: i64 = 64 * 1024 * 1024;

/// Secondary indexes of the edge mirror: base name, indexed columns, unique.
/// SQLite index names are database-global and keep their name through a
/// table rename, so a shadow table cannot reuse the live table's names; the
/// two generations alternate between the base names and
/// `{base}{ALT_INDEX_SUFFIX}`.
const EDGE_INDEXES: [(&str, &str, bool); 4] = [
    ("idx_edges_from", "from_entity", false),
    ("idx_edges_to", "to_entity", false),
    ("idx_edges_strength", "strength DESC", false),
    (EDGE_PAIR_INDEX, "from_entity, to_entity", true),
];
const EDGE_PAIR_INDEX: &str = "idx_edge_pair";
const ALT_INDEX_SUFFIX: &str = "_alt";

fn entities_table_ddl(table: &str) -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {table} (
            uuid TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '[]',
            salience REAL NOT NULL DEFAULT 0.5,
            mention_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            embedding BLOB
        );"
    )
}

fn edges_table_ddl(table: &str, entities_table: &str) -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {table} (
            uuid TEXT PRIMARY KEY,
            from_entity TEXT NOT NULL,
            to_entity TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            strength REAL NOT NULL,
            tier TEXT NOT NULL DEFAULT 'L1Working',
            ltp_status TEXT NOT NULL DEFAULT 'None',
            activation_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            last_activated TEXT NOT NULL,
            context TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (from_entity) REFERENCES {entities_table}(uuid),
            FOREIGN KEY (to_entity) REFERENCES {entities_table}(uuid)
        );"
    )
}

fn index_exists(conn: &Connection, name: &str) -> Result<bool> {
    Ok(conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1",
            [name],
            |_| Ok(()),
        )
        .optional()?
        .is_some())
}

/// Create each edge-mirror index the live `edges` table lacks in BOTH name
/// generations, so a store whose live mirror carries the alternate names is
/// not given a duplicate set on the next open.
fn ensure_edge_indexes(conn: &Connection) -> Result<()> {
    for (base, columns, unique) in EDGE_INDEXES {
        let alt = format!("{base}{ALT_INDEX_SUFFIX}");
        if index_exists(conn, base)? || index_exists(conn, &alt)? {
            continue;
        }
        let unique = if unique { "UNIQUE " } else { "" };
        conn.execute_batch(&format!(
            "CREATE {unique}INDEX IF NOT EXISTS {base} ON edges({columns});"
        ))?;
    }
    Ok(())
}

/// Pragmas shared by the two writer connections (projection and mirror).
fn configure_writer(conn: &Connection) -> Result<()> {
    // WAL mode: concurrent readers, no blocking
    conn.pragma_update(None, "journal_mode", "WAL")?;
    // NORMAL sync: survives process crash, not power loss (matches veld's RocksDB async default)
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    // 8MB cache for gap analysis queries
    conn.pragma_update(None, "cache_size", "-8192")?;
    // Enable foreign keys
    conn.pragma_update(None, "foreign_keys", "ON")?;
    conn.pragma_update(None, "journal_size_limit", WAL_SIZE_LIMIT_BYTES)?;
    // Busy timeout: wait up to 5s instead of failing immediately on contention
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(())
}

/// Statistics from a retention cleanup operation
#[derive(Debug, Default)]
pub struct CleanupStats {
    pub gaps_deleted: usize,
    pub thoughts_deleted: usize,
}

pub const CURRENT_SCHEMA_VERSION: i32 = 2;

/// Per-column encryption toggles for the slow store (encryption-v2). Each is
/// independent and only takes effect when a keystore-derived encryptor is
/// configured. Read-side decryption is marker-based, so flipping a toggle is
/// safe for already-written rows (old rows still decode by their marker).
///   - `payload` (default ON): the `memory_bincode` blob.
///   - `graph` (default off): free-text content with no SQL readers — entity
///     labels/summary + edge context. Entity `name` and edge `relation_type`
///     stay plaintext because the gap-detection queries read and group on them
///     (encrypting those needs the gap subsystem to decrypt — a follow-up);
///     structural keys (uuid, from/to) stay plaintext for JOINs.
///   - `embeddings` (default off): entity embedding BLOBs (no semantic SQL use).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlowStoreEncrypt {
    pub payload: bool,
    pub graph: bool,
    pub embeddings: bool,
}

impl SlowStoreEncrypt {
    fn from_env() -> Self {
        let on = |k: &str, default: bool| {
            std::env::var(k)
                .map(|v| {
                    let v = v.trim().to_ascii_lowercase();
                    v == "true" || v == "1"
                })
                .unwrap_or(default)
        };
        Self {
            payload: on("VELD_SLOW_STORE_ENCRYPT_PAYLOAD", true),
            graph: on("VELD_SLOW_STORE_ENCRYPT_GRAPH", false),
            embeddings: on("VELD_SLOW_STORE_ENCRYPT_EMBEDDINGS", false),
        }
    }
}

/// Encrypt `bytes` iff an encryptor is present and `enabled`; else passthrough.
fn seal_if(
    enc: Option<&SecretCryptor>,
    bytes: &[u8],
    enabled: bool,
    aad_ctx: &[u8],
) -> Result<Vec<u8>> {
    match enc {
        Some(e) if enabled => e.encrypt_bytes(bytes, aad_ctx),
        _ => Ok(bytes.to_vec()),
    }
}

/// Seal a TEXT column to a SQLite value: a BLOB ciphertext when an encryptor is
/// present and `enabled`, otherwise the plaintext as TEXT (so storage class —
/// and any TEXT reader — is unchanged when the toggle is off).
fn seal_text_value(
    enc: Option<&SecretCryptor>,
    s: &str,
    enabled: bool,
    aad_ctx: &[u8],
) -> Result<rusqlite::types::Value> {
    match enc {
        Some(e) if enabled => Ok(rusqlite::types::Value::Blob(
            e.encrypt_bytes(s.as_bytes(), aad_ctx)?,
        )),
        _ => Ok(rusqlite::types::Value::Text(s.to_string())),
    }
}

/// Decrypt `bytes` iff it carries the encrypted-record marker — independent of
/// any toggle, so toggling a column off still reads previously-encrypted rows.
/// Errors if marked but no key is configured.
fn open_field(enc: Option<&SecretCryptor>, bytes: Vec<u8>, aad_ctx: &[u8]) -> Result<Vec<u8>> {
    match enc {
        Some(e) if SecretCryptor::is_encrypted(&bytes) => e.decrypt_bytes(&bytes, aad_ctx),
        None if SecretCryptor::is_encrypted(&bytes) => Err(anyhow::anyhow!(
            "slow store column is encrypted but no keystore/passphrase is configured \
             (VELD_KEYSTORE_PATH / VELD_MASTER_PASSPHRASE)"
        )),
        _ => Ok(bytes),
    }
}

/// SQLite-backed slow store for relational queries on the knowledge graph.
///
/// Runs in WAL mode: concurrent reads, single writer, no locking issues.
/// Periodically synced from the RocksDB fast store (GraphMemory).
pub struct SlowStore {
    pub(crate) conn: Mutex<Connection>,
    /// Pool of read-only connections. WAL allows many concurrent readers
    /// alongside the single writer, but a lone `Mutex<Connection>` serialized
    /// every read behind every write (and behind every other read). Reads now
    /// check a connection out of this pool, so a long gap-analysis query no
    /// longer blocks a live projection write — or another reader.
    read_pool: ReadPool,
    /// Optional purpose-bound encryptor (encryption-v2) keystore-derived
    /// (XChaCha20-Poly1305, "slow-store" purpose key) from `VELD_KEYSTORE_PATH` +
    /// `VELD_MASTER_PASSPHRASE`; `None` (unset) stores plaintext (backward
    /// compatible). Which columns it covers is governed by [`enc`](Self::enc).
    encryptor: Option<SecretCryptor>,
    /// Per-column encryption toggles (see [`SlowStoreEncrypt`]). Only meaningful
    /// when `encryptor` is `Some`.
    enc: SlowStoreEncrypt,
    path: PathBuf,
    /// Writer connection used only by graph-mirror rebuilds, opened on the
    /// first rebuild, so a rebuild never holds `conn` (the projection's).
    mirror_conn: Mutex<Option<Connection>>,
    /// A mirror rebuild holds this; see [`SlowStore::begin_sync`].
    sync_in_flight: AtomicBool,
    /// When the last mirror rebuild finished (successfully or not).
    last_sync: Mutex<Option<std::time::Instant>>,
    /// The change-log position the mirror reflects; `None` when unknown.
    mirror_cursor: Mutex<Option<ChangeCursor>>,
    /// Projection writes waiting for `conn`; see [`SlowStore::writer`].
    writers_waiting: AtomicUsize,
}

/// Exclusive right to rebuild a store's graph mirror, from
/// [`SlowStore::begin_sync`]. Releases the single-flight slot on drop, so a
/// rebuild that errors or panics never wedges later ones.
#[must_use = "dropping the token releases the rebuild slot without rebuilding"]
pub struct MirrorSyncToken<'a> {
    store: &'a SlowStore,
    /// A rebuild ran under this token; dropping it restarts the TTL clock.
    rebuilt: bool,
}

impl MirrorSyncToken<'_> {
    /// Rebuild the mirror from a full snapshot of the graph. The TTL clock
    /// restarts when this returns, whether or not the rebuild succeeded, so a
    /// failing rebuild is not retried back to back.
    pub fn rebuild(
        mut self,
        entities: &[EntityNode],
        edges: &[RelationshipEdge],
    ) -> Result<SyncStats> {
        self.rebuild_from(
            &mut mirror_delta::SliceSource::new(entities, edges),
            &mut || {},
        )
    }

    /// Rebuild the mirror from `source`, a chunk at a time. The mirror's cursor
    /// is cleared; set it once the rows changed during the read are applied.
    /// `between_chunks` runs after each committed chunk.
    pub fn rebuild_from(
        &mut self,
        source: &mut dyn MirrorSource,
        between_chunks: &mut dyn FnMut(),
    ) -> Result<SyncStats> {
        self.rebuilt = true;
        *self.store.mirror_cursor.lock() = None;
        self.store.rebuild_mirror_from(source, between_chunks)
    }

    /// Apply the rows `changes` names, read fresh through `lookup`.
    pub fn apply_changes(
        &mut self,
        changes: &GraphChanges,
        lookup: &mut dyn GraphLookup,
        between_chunks: &mut dyn FnMut(),
    ) -> Result<SyncStats> {
        self.store
            .apply_graph_changes(changes, lookup, between_chunks)
    }

    /// Record the change-log position the mirror now reflects.
    pub fn set_cursor(&self, cursor: Option<ChangeCursor>) {
        *self.store.mirror_cursor.lock() = cursor;
    }
}

impl Drop for MirrorSyncToken<'_> {
    fn drop(&mut self) {
        if self.rebuilt {
            *self.store.last_sync.lock() = Some(std::time::Instant::now());
        }
        self.store.sync_in_flight.store(false, Ordering::Release);
    }
}

/// Maximum reader connections kept idle in the pool. Bursts beyond this open
/// transient connections that are closed on return rather than pooled, so a
/// spike can't pin unbounded memory (each reader carries its own page cache).
const READ_POOL_MAX_IDLE: usize = 4;

/// A pool of read-only SQLite connections over the single WAL database.
///
/// Connections are opened lazily and reused. Each is `query_only` (writes
/// error) and `NO_MUTEX` (so it must be touched by one thread at a time — the
/// checkout/return discipline guarantees that). Readers are full WAL
/// participants: they observe a consistent snapshot concurrently with the
/// writer.
struct ReadPool {
    idle: Mutex<Vec<Connection>>,
    path: PathBuf,
}

impl ReadPool {
    fn new(path: PathBuf) -> Self {
        Self {
            idle: Mutex::new(Vec::new()),
            path,
        }
    }

    /// Open a fresh reader. Opened `READ_WRITE` (not `READ_ONLY`) so it can
    /// initialise the WAL shared-memory index — a pure read-only handle can
    /// fail to attach to a WAL database — then pinned to `query_only` so it can
    /// never actually mutate.
    fn open_reader(path: &Path) -> Result<Connection> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .context("Failed to open slow store reader connection")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.pragma_update(None, "cache_size", "-4096")?;
        conn.pragma_update(None, "query_only", "ON")?;
        Ok(conn)
    }

    /// Check out a reader: reuse an idle one or open a new one.
    fn checkout(&self) -> Result<PooledConn<'_>> {
        let reused = self.idle.lock().pop();
        let conn = match reused {
            Some(conn) => conn,
            None => Self::open_reader(&self.path)?,
        };
        Ok(PooledConn {
            pool: self,
            conn: Some(conn),
        })
    }

    /// Return a reader to the idle set, or drop it if the pool is full.
    fn put_back(&self, conn: Connection) {
        let mut idle = self.idle.lock();
        if idle.len() < READ_POOL_MAX_IDLE {
            idle.push(conn);
        }
    }
}

/// RAII handle to a pooled reader. Derefs to [`Connection`] and returns the
/// connection to the pool on drop.
pub(crate) struct PooledConn<'a> {
    pool: &'a ReadPool,
    conn: Option<Connection>,
}

impl Deref for PooledConn<'_> {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        self.conn
            .as_ref()
            .expect("pooled connection present until drop")
    }
}

impl Drop for PooledConn<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            self.pool.put_back(conn);
        }
    }
}

/// One-off for `veld reseal-journal`: seal the plaintext memory payloads of the
/// slow store at `path` under `cryptor`. Returns (rows, plaintext rows).
pub fn reseal_plaintext_payloads(
    path: &Path,
    cryptor: SecretCryptor,
    dry_run: bool,
) -> Result<(u64, u64)> {
    SlowStore::open_with_encryptor(path, Some(cryptor))?.reseal_plaintext_payloads(dry_run)
}

impl SlowStore {
    /// Open or create the slow store database. Encryption of the memory payload is
    /// enabled iff `VELD_KEYSTORE_PATH` + `VELD_MASTER_PASSPHRASE` are set.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_encryptor(path, SecretCryptor::from_env("slow-store")?)
    }

    /// Open with an explicit encryptor; toggles come from the environment.
    /// Production opens via [`open`](Self::open) (which derives the key from the
    /// keystore); tests inject a key directly.
    pub(crate) fn open_with_encryptor(
        path: &Path,
        encryptor: Option<SecretCryptor>,
    ) -> Result<Self> {
        Self::open_with_encryptor_and_toggles(path, encryptor, SlowStoreEncrypt::from_env())
    }

    /// Open with an explicit encryptor AND explicit per-column toggles (tests use
    /// this to exercise graph/embedding encryption without touching process env).
    pub(crate) fn open_with_encryptor_and_toggles(
        path: &Path,
        encryptor: Option<SecretCryptor>,
        enc: SlowStoreEncrypt,
    ) -> Result<Self> {
        let conn = Self::open_writer(path)?;

        let store = Self {
            conn: Mutex::new(conn),
            read_pool: ReadPool::new(path.to_owned()),
            encryptor,
            enc,
            path: path.to_owned(),
            mirror_conn: Mutex::new(None),
            sync_in_flight: AtomicBool::new(false),
            last_sync: Mutex::new(None),
            mirror_cursor: Mutex::new(None),
            writers_waiting: AtomicUsize::new(0),
        };
        store.create_schema()?;
        store.check_schema_version()?;
        Ok(store)
    }

    /// The mirror's writer: no automatic checkpoint, which would run inside a
    /// commit while the write turn is held; the mirror checkpoints between its
    /// transactions instead.
    fn open_mirror_writer(path: &Path) -> Result<Connection> {
        let conn = Self::open_writer(path)?;
        conn.pragma_update(None, "wal_autocheckpoint", 0)?;
        Ok(conn)
    }

    fn open_writer(path: &Path) -> Result<Connection> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .context("Failed to open slow store SQLite database")?;
        configure_writer(&conn)?;
        Ok(conn)
    }

    /// The projection connection, as every projection write takes it. A
    /// writer that has to wait says so, and the mirror transaction holding the
    /// connection commits at its next step and hands it over.
    pub(crate) fn writer(&self) -> parking_lot::MutexGuard<'_, Connection> {
        if let Some(conn) = self.conn.try_lock() {
            return conn;
        }
        self.writers_waiting.fetch_add(1, Ordering::AcqRel);
        let conn = self.conn.lock();
        self.writers_waiting.fetch_sub(1, Ordering::AcqRel);
        conn
    }

    /// Run a write against the projection connection, latching the store when
    /// the write failed because the disk could not take it.
    ///
    /// The slow store is a store like any other: a full disk fails its
    /// writes, and until it was latched those failures left `/health`
    /// reporting a healthy process while the projection silently stopped
    /// advancing. A successful write clears the latch, exactly as it does for
    /// the primary store.
    pub(crate) fn write<T>(
        &self,
        op: impl FnOnce(&rusqlite::Connection) -> Result<T>,
    ) -> Result<T> {
        let conn = self.writer();
        crate::storage::write_latch::guard_path(&self.path, || op(&conn))
    }

    /// Check out a pooled read-only connection. All read paths use this instead
    /// of locking the write `conn`, so reads run concurrently with the writer
    /// (and with one another) under WAL rather than serializing on one mutex.
    pub(crate) fn read(&self) -> Result<PooledConn<'_>> {
        self.read_pool.checkout()
    }

    /// Encrypt a memory payload for at-rest storage when an encryptor is
    /// configured; otherwise pass the plaintext through unchanged.
    pub(crate) fn maybe_encrypt(&self, memory_id: &str, plaintext: &[u8]) -> Result<Vec<u8>> {
        seal_if(
            self.encryptor.as_ref(),
            plaintext,
            self.enc.payload,
            memory_id.as_bytes(),
        )
    }

    /// Inverse of [`maybe_encrypt`](Self::maybe_encrypt). Decrypts marked blobs,
    /// passes plaintext (pre-encryption) rows through, and errors if a blob is
    /// encrypted but no key is configured (key removed after encrypting).
    pub(crate) fn maybe_decrypt(&self, memory_id: &str, stored: Vec<u8>) -> Result<Vec<u8>> {
        open_field(self.encryptor.as_ref(), stored, memory_id.as_bytes())
    }

    fn create_schema(&self) -> Result<()> {
        let conn = self.conn.lock();
        // Mirror of GraphMemory entities and relationship edges (rebuilt
        // periodically). The directional pair index on edges handles A→B as
        // one entry.
        conn.execute_batch(&entities_table_ddl("entities"))?;
        conn.execute_batch(&edges_table_ddl("edges", "entities"))?;
        ensure_edge_indexes(&conn)?;
        conn.execute_batch(
            "
            -- Detected gap topologies
            CREATE TABLE IF NOT EXISTS gap_topologies (
                id TEXT PRIMARY KEY,
                gap_type TEXT NOT NULL,
                shape_signature TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                missing_links_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                embedding_distance REAL,
                impact_score REAL NOT NULL DEFAULT 0.0,
                detected_at TEXT NOT NULL,
                last_verified TEXT NOT NULL,
                resolved_at TEXT,
                scope TEXT NOT NULL DEFAULT 'content'
            );

            CREATE INDEX IF NOT EXISTS idx_gaps_type ON gap_topologies(gap_type);
            CREATE INDEX IF NOT EXISTS idx_gaps_confidence
                ON gap_topologies(confidence DESC);
            CREATE INDEX IF NOT EXISTS idx_gaps_unresolved
                ON gap_topologies(resolved_at) WHERE resolved_at IS NULL;

            -- Generated thoughts from gap analysis
            CREATE TABLE IF NOT EXISTS thoughts (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                scope TEXT NOT NULL,
                confidence REAL NOT NULL,
                description TEXT NOT NULL,
                hypothesis TEXT,
                evidence_json TEXT NOT NULL DEFAULT '[]',
                impact_score REAL NOT NULL DEFAULT 0.0,
                entities_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                surfaced_count INTEGER NOT NULL DEFAULT 0,
                dismissed INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_thoughts_active
                ON thoughts(dismissed, confidence DESC)
                WHERE dismissed = 0;

            -- Projection of the intent log: one row per live memory per user.
            -- (user_id, memory_id) is the natural idempotency key — replay-safe
            -- because UPSERTs collapse duplicate applies. `lsn` is carried as a
            -- monotonic stamp so a concurrent replay vs. live write can resolve
            -- the conflict by keeping the higher LSN (write-skew guard).
            CREATE TABLE IF NOT EXISTS memories (
                user_id TEXT NOT NULL,
                memory_id TEXT NOT NULL,
                lsn INTEGER NOT NULL,
                memory_bincode BLOB NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, memory_id)
            );

            CREATE INDEX IF NOT EXISTS idx_memories_user
                ON memories(user_id);
            CREATE INDEX IF NOT EXISTS idx_memories_lsn
                ON memories(lsn);

            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER NOT NULL,
                applied_at TEXT NOT NULL
            );
        ",
        )?;
        Ok(())
    }

    /// Check and apply schema migrations.
    ///
    /// On a fresh database, inserts version 1. On an existing database,
    /// runs any pending migrations up to CURRENT_SCHEMA_VERSION.
    fn check_schema_version(&self) -> Result<()> {
        let conn = self.conn.lock();

        let current_version: Option<i32> = conn
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .context("Failed to query schema version")?;

        match current_version {
            None => {
                // New database — insert initial version
                let now = Utc::now().to_rfc3339();
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?1, ?2)",
                    params![CURRENT_SCHEMA_VERSION, now],
                )?;
                tracing::info!(
                    "SlowStore: initialized schema version {}",
                    CURRENT_SCHEMA_VERSION
                );
            }
            Some(v) if v < CURRENT_SCHEMA_VERSION => {
                // Run forward migrations. `create_schema` is idempotent
                // (every CREATE uses IF NOT EXISTS), so it has already
                // materialised any new tables/indexes added in v2+. The
                // migration here just records the version bump so future
                // boots stop trying to migrate again.
                let now = Utc::now().to_rfc3339();
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?1, ?2)",
                    params![CURRENT_SCHEMA_VERSION, now],
                )?;
                tracing::info!(
                    "SlowStore: migrated schema from version {} to {}",
                    v,
                    CURRENT_SCHEMA_VERSION
                );
            }
            Some(v) => {
                tracing::info!("SlowStore: schema version {} (current)", v);
            }
        }

        Ok(())
    }

    /// Delete old resolved gaps and dismissed thoughts beyond the retention window.
    ///
    /// This prevents the slow store from growing unboundedly with stale data.
    /// Only removes data that has already been acted on (resolved/dismissed).
    pub fn cleanup_old_data(&self, max_age_days: u32) -> Result<CleanupStats> {
        let cutoff = Utc::now() - Duration::days(max_age_days as i64);
        let cutoff_str = cutoff.to_rfc3339();
        let mut conn = self.conn.lock();

        // Both deletes in one transaction so a crash between them can't leave a
        // half-completed cleanup; either both retention sweeps land or neither.
        let tx = conn.transaction()?;
        let gaps_deleted = tx.execute(
            "DELETE FROM gap_topologies WHERE resolved_at IS NOT NULL AND detected_at < ?1",
            params![cutoff_str],
        )?;
        let thoughts_deleted = tx.execute(
            "DELETE FROM thoughts WHERE dismissed = 1 AND created_at < ?1",
            params![cutoff_str],
        )?;
        tx.commit()?;

        tracing::info!(
            "SlowStore cleanup: {} resolved gaps and {} dismissed thoughts removed (cutoff: {} days)",
            gaps_deleted,
            thoughts_deleted,
            max_age_days
        );

        Ok(CleanupStats {
            gaps_deleted,
            thoughts_deleted,
        })
    }

    /// Claim the right to rebuild the graph mirror. Returns `None` when a
    /// rebuild is already in flight on this store, or the last one finished
    /// less than `ttl` ago; the caller then serves the existing mirror. Every
    /// rebuild path goes through here, so callers cannot stack rebuilds.
    pub fn begin_sync(&self, ttl: std::time::Duration) -> Option<MirrorSyncToken<'_>> {
        // The TTL read and the slot claim happen under one lock, and
        // `MirrorSyncToken::rebuild` stamps under it before the slot is
        // released, so a caller cannot slip in between a finished rebuild
        // and its stamp.
        let last = self.last_sync.lock();
        if last.is_some_and(|at| at.elapsed() < ttl) {
            return None;
        }
        self.sync_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(MirrorSyncToken {
            store: self,
            rebuilt: false,
        })
    }

    /// Claim the sync slot for an incremental sync: no TTL, only one sync in
    /// flight. `None` while another holds the slot.
    pub fn begin_incremental(&self) -> Option<MirrorSyncToken<'_>> {
        self.sync_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(MirrorSyncToken {
            store: self,
            rebuilt: false,
        })
    }

    /// The change-log position the mirror reflects, when known.
    pub fn mirror_cursor(&self) -> Option<ChangeCursor> {
        *self.mirror_cursor.lock()
    }

    /// True until the first mirror rebuild starts.
    pub fn never_synced(&self) -> bool {
        self.last_sync.lock().is_none()
    }

    /// Rebuild the entity/edge mirror from a full graph snapshot, unless a
    /// rebuild is already in flight (then `skipped` is set and the existing
    /// mirror stands). No TTL: callers that want one use
    /// [`begin_sync`](Self::begin_sync).
    ///
    /// Full-mirror semantics: every caller passes the complete graph
    /// (`get_all_entities` + `get_all_relationships`), so entities/edges
    /// removed from the live graph (decay, prune, forget) disappear from the
    /// mirror rather than lingering as stale rows — closing both an
    /// unbounded-growth leak and a stale-PII retention gap.
    pub fn sync_from_graph(
        &self,
        entities: &[EntityNode],
        edges: &[RelationshipEdge],
    ) -> Result<SyncStats> {
        match self.begin_sync(std::time::Duration::ZERO) {
            Some(token) => token.rebuild(entities, edges),
            None => {
                tracing::debug!("SlowStore sync skipped: a mirror rebuild is already in flight");
                Ok(SyncStats {
                    mode: SyncMode::Skipped,
                    skipped: true,
                    ..SyncStats::default()
                })
            }
        }
    }

    /// Build the new mirror into shadow tables on the mirror connection in
    /// chunked transactions, swap it in atomically, drop the old tables and
    /// checkpoint the WAL. `between_chunks` runs after each committed chunk,
    /// with no transaction open.
    fn rebuild_mirror_from(
        &self,
        source: &mut dyn MirrorSource,
        between_chunks: &mut dyn FnMut(),
    ) -> Result<SyncStats> {
        let _span = tracing::info_span!("slow_store.sync").entered();

        let start = std::time::Instant::now();
        *self.last_sync.lock() = Some(start);
        let mut stats = SyncStats::default();
        let mut guard = self.mirror_conn.lock();
        if guard.is_none() {
            *guard = Some(Self::open_mirror_writer(&self.path)?);
        }
        let conn = guard.as_mut().expect("mirror connection opened above");
        let _paused = self.pause_projection_checkpoints()?;

        // Shadow or retired tables left by a rebuild that died part-way are
        // garbage; their indexes go with them, freeing the index names. Child
        // tables go first, so no drop has a referencing table.
        for table in [
            "edges_shadow",
            "entities_shadow",
            "edges_old",
            "entities_old",
        ] {
            self.clear_and_drop(conn, table, between_chunks)?;
        }
        let suffix = if index_exists(conn, EDGE_PAIR_INDEX)? {
            ALT_INDEX_SUFFIX
        } else {
            ""
        };
        let mut ddl = entities_table_ddl("entities_shadow");
        ddl.push_str(&edges_table_ddl("edges_shadow", "entities_shadow"));
        for (base, columns, unique) in EDGE_INDEXES {
            let unique = if unique { "UNIQUE " } else { "" };
            ddl.push_str(&format!(
                "CREATE {unique}INDEX {base}{suffix} ON edges_shadow({columns});"
            ));
        }
        let turn = self.conn.lock();
        conn.execute_batch(&ddl)?;
        drop(turn);

        let (enc, toggles) = (self.encryptor.as_ref(), &self.enc);
        let mut synced: HashSet<Uuid> = HashSet::new();
        while let Some(entities) = source.next_entities()? {
            let mut rest = entities.as_slice();
            if rest.is_empty() {
                continue;
            }
            self.budgeted_writes(conn, between_chunks, |tx| {
                let (step, more) = next_step(&mut rest);
                Self::sync_entities(tx, "entities_shadow", step, &mut stats, enc, toggles)?;
                synced.extend(step.iter().map(|e| e.uuid));
                Ok(more)
            })?;
        }
        while let Some(edges) = source.next_relationships()? {
            let mut rest = edges.as_slice();
            if rest.is_empty() {
                continue;
            }
            self.budgeted_writes(conn, between_chunks, |tx| {
                let (step, more) = next_step(&mut rest);
                Self::sync_edges(tx, "edges_shadow", step, &synced, &mut stats, enc, toggles)?;
                Ok(more)
            })?;
        }

        // Renames rewrite the foreign keys to follow their parent: edges_old
        // ends up referencing entities_old, the new edges referencing the new
        // entities.
        let turn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "ALTER TABLE edges RENAME TO edges_old;
             ALTER TABLE entities RENAME TO entities_old;
             ALTER TABLE entities_shadow RENAME TO entities;
             ALTER TABLE edges_shadow RENAME TO edges;",
        )?;
        tx.commit()?;
        parking_lot::MutexGuard::unlock_fair(turn);
        self.clear_and_drop(conn, "edges_old", between_chunks)?;
        self.clear_and_drop(conn, "entities_old", between_chunks)?;

        // The rebuild pushes the whole mirror through the WAL; fold it back
        // into the database without waiting on readers or the projection.
        let (busy, wal_pages, checkpointed): (i64, i64, i64) =
            conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        tracing::debug!(
            busy,
            wal_pages,
            checkpointed,
            "SlowStore mirror rebuild: passive WAL checkpoint"
        );

        stats.duration_ms = start.elapsed().as_millis() as u64;
        if stats.edges_dangling > 0 {
            tracing::warn!(
                dangling = stats.edges_dangling,
                "SlowStore sync left out edges whose endpoint is not in the graph's entities"
            );
        }

        tracing::info!(
            "SlowStore sync complete: {} entities, {} edges ({} memory co-retrieval edges left out) in {}ms",
            stats.entities_upserted,
            stats.edges_upserted,
            stats.edges_between_memories,
            stats.duration_ms
        );
        Ok(stats)
    }

    fn sync_entities(
        tx: &Transaction,
        table: &str,
        entities: &[EntityNode],
        stats: &mut SyncStats,
        enc: Option<&SecretCryptor>,
        toggles: &SlowStoreEncrypt,
    ) -> Result<()> {
        let mut stmt = tx.prepare_cached(&format!(
            "INSERT INTO {table} (uuid, name, labels, salience, mention_count,
                                  created_at, last_seen_at, summary, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(uuid) DO UPDATE SET
                name = excluded.name,
                labels = excluded.labels,
                salience = excluded.salience,
                mention_count = excluded.mention_count,
                last_seen_at = excluded.last_seen_at,
                summary = excluded.summary,
                embedding = excluded.embedding"
        ))?;

        for entity in entities {
            let labels_json =
                serde_json::to_string(&entity.labels).unwrap_or_else(|_| "[]".to_string());
            // Graph free-text content (labels, summary) is encrypted when the
            // graph toggle is on — these have no SQL readers. `entity.name` stays
            // PLAINTEXT: the gap-detection queries (find_star_gaps etc.) read and
            // group on it, so encrypting it would need those queries to decrypt
            // (tracked follow-up). `uuid` stays plaintext for JOINs.
            // AAD-bind the sealed columns to this entity's uuid.
            let entity_uuid = entity.uuid.to_string();
            let labels_col =
                seal_text_value(enc, &labels_json, toggles.graph, entity_uuid.as_bytes())?;
            let summary_col =
                seal_text_value(enc, &entity.summary, toggles.graph, entity_uuid.as_bytes())?;
            // Embedding BLOB: encrypted when the embeddings toggle is on.
            let embedding_blob: Option<Vec<u8>> = entity
                .name_embedding
                .as_ref()
                .map(|emb| -> Result<Vec<u8>> {
                    let raw: Vec<u8> = emb.iter().flat_map(|f| f.to_le_bytes()).collect();
                    seal_if(enc, &raw, toggles.embeddings, entity_uuid.as_bytes())
                })
                .transpose()?;

            stmt.execute(params![
                entity.uuid.to_string(),
                entity.name,
                labels_col,
                entity.salience,
                entity.mention_count,
                entity.created_at.to_rfc3339(),
                entity.last_seen_at.to_rfc3339(),
                summary_col,
                embedding_blob,
            ])?;
            stats.entities_upserted += 1;
        }
        Ok(())
    }

    /// Mirrors the edges between synced entities. GraphMemory keeps memory
    /// co-retrieval edges (`CoRetrieved`, endpoints are memory ids; edges written
    /// before `created_by` existed read back as `CoOccurrence`) beside entity
    /// edges; those, and any edge to an entity the graph no longer returns, would
    /// break the entities foreign key and roll back the whole sync, so they are
    /// counted and left out.
    fn sync_edges(
        tx: &Transaction,
        table: &str,
        edges: &[RelationshipEdge],
        synced: &HashSet<Uuid>,
        stats: &mut SyncStats,
        enc: Option<&SecretCryptor>,
        toggles: &SlowStoreEncrypt,
    ) -> Result<()> {
        let mut stmt = tx.prepare_cached(&edge_upsert_sql(table))?;
        for edge in edges {
            if !synced.contains(&edge.from_entity) || !synced.contains(&edge.to_entity) {
                count_left_out(edge, stats);
                continue;
            }
            Self::insert_edge(&mut stmt, edge, enc, toggles)?;
            stats.edges_upserted += 1;
        }
        Ok(())
    }

    /// Write `edge` through an [`edge_upsert_sql`] statement.
    fn insert_edge(
        stmt: &mut rusqlite::CachedStatement<'_>,
        edge: &RelationshipEdge,
        enc: Option<&SecretCryptor>,
        toggles: &SlowStoreEncrypt,
    ) -> Result<()> {
        let tier_str = match edge.tier {
            EdgeTier::L1Working => "L1Working",
            EdgeTier::L2Episodic => "L2Episodic",
            EdgeTier::L3Semantic => "L3Semantic",
        };
        let ltp_str = match edge.ltp_status {
            LtpStatus::None => "None",
            LtpStatus::Burst { .. } => "Burst",
            LtpStatus::Weekly => "Weekly",
            LtpStatus::Full => "Full",
        };

        // Edge free-text `context` is encrypted when the graph toggle is on
        // (no SQL readers). `relation_type` stays PLAINTEXT — the gap queries
        // read/group on it; from/to/strength are structural.
        let edge_uuid = edge.uuid.to_string();
        let context_col = seal_text_value(enc, &edge.context, toggles.graph, edge_uuid.as_bytes())?;
        stmt.execute(params![
            edge.uuid.to_string(),
            edge.from_entity.to_string(),
            edge.to_entity.to_string(),
            edge.relation_type.as_str(),
            edge.strength,
            tier_str,
            ltp_str,
            edge.activation_count,
            edge.created_at.to_rfc3339(),
            edge.last_activated.to_rfc3339(),
            context_col,
        ])?;
        Ok(())
    }

    /// Database file path
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Insert into an edge mirror table. The conflict target is the directed pair:
/// GraphMemory holds several edges per pair (one per relation type), and the
/// mirror keeps the strongest, ties to the lower uuid, whatever order they
/// arrive in.
fn edge_upsert_sql(table: &str) -> String {
    format!(
        "INSERT INTO {table} (uuid, from_entity, to_entity, relation_type, strength,
                              tier, ltp_status, activation_count, created_at,
                              last_activated, context)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
         ON CONFLICT(from_entity, to_entity) DO UPDATE SET
            uuid = excluded.uuid,
            relation_type = excluded.relation_type,
            strength = excluded.strength,
            tier = excluded.tier,
            ltp_status = excluded.ltp_status,
            activation_count = excluded.activation_count,
            created_at = excluded.created_at,
            last_activated = excluded.last_activated,
            context = excluded.context
         WHERE excluded.strength > {table}.strength
            OR (excluded.strength = {table}.strength AND excluded.uuid < {table}.uuid)"
    )
}

/// Count an edge the mirror leaves out because an endpoint is not mirrored.
fn count_left_out(edge: &RelationshipEdge, stats: &mut SyncStats) {
    if edge.relation_type == RelationType::CoRetrieved
        || edge.created_by == EdgeSource::Coactivation
    {
        stats.edges_between_memories += 1;
    } else {
        stats.edges_dangling += 1;
    }
}

/// SlowStore implements GapStore for SQL-backed gap detection.
impl GapStore for SlowStore {
    fn find_open_triads(
        &self,
        min_strength: f32,
        limit: usize,
    ) -> anyhow::Result<Vec<super::slow_store::RawOpenTriad>> {
        SlowStore::find_open_triads(self, min_strength, limit)
    }
    fn find_diamond_gaps(
        &self,
        min_strength: f32,
        limit: usize,
    ) -> anyhow::Result<Vec<super::slow_store::RawDiamondGap>> {
        SlowStore::find_diamond_gaps(self, min_strength, limit)
    }
    fn find_star_gaps(
        &self,
        min_spokes: usize,
        max_connectivity: f32,
        limit: usize,
    ) -> anyhow::Result<Vec<super::slow_store::RawStarGap>> {
        SlowStore::find_star_gaps(self, min_spokes, max_connectivity, limit)
    }
    fn get_adjacency_list(
        &self,
        min_strength: f32,
    ) -> anyhow::Result<std::collections::HashMap<String, Vec<String>>> {
        SlowStore::get_adjacency_list(self, min_strength)
    }
    fn get_entity_names(
        &self,
        uuids: &[&str],
    ) -> anyhow::Result<std::collections::HashMap<String, String>> {
        SlowStore::get_entity_names(self, uuids)
    }
    fn load_embeddings(
        &self,
        uuids: &[&str],
    ) -> anyhow::Result<std::collections::HashMap<String, Vec<f32>>> {
        SlowStore::load_embeddings(self, uuids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::NamedTempFile;

    #[test]
    fn test_slow_store_opens_and_creates_schema() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        assert_eq!(store.entity_count().unwrap(), 0);
        assert_eq!(store.edge_count().unwrap(), 0);
    }

    #[test]
    fn test_store_and_get_thought() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        store
            .store_thought(
                "t-001",
                "missing_connection",
                "content",
                0.85,
                "A and C should connect",
                Some("B mediates"),
                "[]",
                0.7,
                "[]",
            )
            .unwrap();
        let thoughts = store.get_active_thoughts(10).unwrap();
        assert_eq!(thoughts.len(), 1);
        assert_eq!(thoughts[0].id, "t-001");
        assert!((thoughts[0].confidence - 0.85).abs() < 0.001);
    }

    #[test]
    fn test_dismiss_thought() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        store
            .store_thought(
                "t-002", "silo", "content", 0.5, "desc", None, "[]", 0.3, "[]",
            )
            .unwrap();
        assert_eq!(store.get_active_thoughts(10).unwrap().len(), 1);
        store.dismiss_thought("t-002").unwrap();
        assert_eq!(store.get_active_thoughts(10).unwrap().len(), 0);
    }

    #[test]
    fn test_store_and_resolve_gap() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        store
            .store_gap(
                "g-001",
                "open_triad",
                "A-B-C",
                "[]",
                "[]",
                0.9,
                Some(0.45),
                0.8,
                "content",
            )
            .unwrap();
        assert_eq!(
            store.get_unresolved_gaps("open_triad", 10).unwrap().len(),
            1
        );
        store.resolve_gap("g-001").unwrap();
        assert!(store
            .get_unresolved_gaps("open_triad", 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_mark_thought_surfaced() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        store
            .store_thought(
                "t-003", "golden", "content", 0.6, "desc", None, "[]", 0.5, "[]",
            )
            .unwrap();
        store.mark_thought_surfaced("t-003").unwrap();
        store.mark_thought_surfaced("t-003").unwrap();
        assert_eq!(store.get_active_thoughts(10).unwrap()[0].surfaced_count, 2);
    }

    #[test]
    fn test_empty_queries() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        assert!(store.load_all_embeddings().unwrap().is_empty());
        assert!(store.get_adjacency_list(0.0).unwrap().is_empty());
        assert!(store.load_all_edge_pairs().unwrap().is_empty());
        assert!(store.get_active_thoughts(10).unwrap().is_empty());
    }

    #[test]
    fn test_cleanup_old_data() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        // Create a thought and dismiss it
        store
            .store_thought(
                "t-cleanup",
                "silo",
                "content",
                0.5,
                "old dismissed thought",
                None,
                "[]",
                0.3,
                "[]",
            )
            .unwrap();
        store.dismiss_thought("t-cleanup").unwrap();

        // Verify the thought exists (dismissed, so not in active list, but in DB)
        {
            let conn = store.conn.lock();
            let count: usize = conn
                .query_row(
                    "SELECT COUNT(*) FROM thoughts WHERE id = 't-cleanup'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1);
        }

        // Cleanup with 0 days cutoff — everything dismissed before now should be removed
        let stats = store.cleanup_old_data(0).unwrap();
        assert_eq!(stats.thoughts_deleted, 1);

        // Verify the thought is gone
        {
            let conn = store.conn.lock();
            let count: usize = conn
                .query_row(
                    "SELECT COUNT(*) FROM thoughts WHERE id = 't-cleanup'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 0);
        }
    }

    fn test_entity(name: &str) -> EntityNode {
        let now = Utc::now();
        EntityNode {
            uuid: uuid::Uuid::new_v4(),
            name: name.to_string(),
            labels: vec![crate::graph_memory::EntityLabel::Person],
            created_at: now,
            last_seen_at: now,
            mention_count: 1,
            summary: String::new(),
            attributes: std::collections::HashMap::new(),
            name_embedding: None,
            salience: 0.5,
            is_proper_noun: true,
            pii_classification: crate::graph_memory::PiiClassification::Clean,
        }
    }

    fn test_edge(
        from: uuid::Uuid,
        to: uuid::Uuid,
        rel: crate::graph_memory::RelationType,
    ) -> RelationshipEdge {
        let now = Utc::now();
        RelationshipEdge {
            uuid: uuid::Uuid::new_v4(),
            from_entity: from,
            to_entity: to,
            relation_type: rel,
            strength: 0.7,
            created_at: now,
            valid_at: now,
            invalidated_at: None,
            source_episode_id: None,
            context: String::new(),
            last_activated: now,
            activation_count: 0,
            ltp_status: LtpStatus::None,
            tier: EdgeTier::L1Working,
            activation_timestamps: None,
            entity_confidence: None,
            created_by: crate::graph_memory::EdgeSource::CoOccurrence,
            forward_strength: 0.0,
            backward_strength: 0.0,
            strengthening_sources: Default::default(),
            last_corroborated: None,
        }
    }

    #[test]
    fn sync_collapses_multiple_relation_types_per_pair() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        let a = test_entity("Alice");
        let b = test_entity("Bob");
        // Two distinct edges between the same directed pair (different relation
        // types + uuids) — exactly what GraphMemory produces. Before the fix
        // the second edge violated idx_edge_pair, an unhandled conflict that
        // aborted the entire sync transaction.
        let e1 = test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::WorksWith);
        let e2 = test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::PartOf);

        let stats = store
            .sync_from_graph(&[a, b], &[e1, e2])
            .expect("sync must not abort on a multi-relation pair");
        assert_eq!(stats.entities_upserted, 2);
        assert_eq!(stats.edges_upserted, 2);
        // Collapsed to one connectivity entry for the directed pair.
        assert_eq!(store.edge_count().unwrap(), 1);
    }

    /// A store holding a pseudo-random graph whose strengths repeat, so ties
    /// are common, and the strength of each of its directed pairs.
    fn random_graph(
        seed: u64,
        nodes: usize,
        edges_per_node: usize,
    ) -> (NamedTempFile, SlowStore, HashMap<(String, String), f32>) {
        const STRENGTHS: [f32; 6] = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0];
        let mut state = seed | 1;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let entities: Vec<EntityNode> = (0..nodes)
            .map(|i| {
                let mut e = test_entity(&format!("E{i}"));
                e.salience = STRENGTHS[next(STRENGTHS.len())];
                e
            })
            .collect();
        let mut strengths = HashMap::new();
        let mut edges = Vec::new();
        for _ in 0..nodes * edges_per_node {
            let (from, to) = (&entities[next(nodes)], &entities[next(nodes)]);
            let key = (from.uuid.to_string(), to.uuid.to_string());
            if strengths.contains_key(&key) {
                continue;
            }
            let mut edge = test_edge(
                from.uuid,
                to.uuid,
                crate::graph_memory::RelationType::RelatedTo,
            );
            edge.strength = STRENGTHS[next(STRENGTHS.len())];
            strengths.insert(key, edge.strength);
            edges.push(edge);
        }
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        store.sync_from_graph(&entities, &edges).unwrap();
        (tmp, store, strengths)
    }

    #[test]
    fn open_triads_found_in_memory_match_the_sql_search() {
        for seed in 1..=12 {
            let (_tmp, store, strength) = random_graph(seed, 40, 4);
            let s = |a: &str, b: &str| strength.get(&(a.to_string(), b.to_string())).copied();
            for limit in [0, 1, 5, 20, 100_000] {
                let fast = store.find_open_triads(0.2, limit).unwrap();
                let sql = store.find_open_triads_sql(0.2, limit).unwrap();
                let sums = |t: &[RawOpenTriad]| -> Vec<f64> {
                    t.iter()
                        .map(|t| f64::from(t.ab_strength) + f64::from(t.bc_strength))
                        .collect()
                };
                assert_eq!(sums(&fast), sums(&sql), "seed {seed} limit {limit}");
                for t in &fast {
                    assert_eq!(s(&t.node_a, &t.node_b), Some(t.ab_strength));
                    assert_eq!(s(&t.node_b, &t.node_c), Some(t.bc_strength));
                    assert!(t.ab_strength >= 0.2 && t.bc_strength >= 0.2);
                    assert_ne!(t.node_a, t.node_c);
                    assert!(s(&t.node_a, &t.node_c).is_none() && s(&t.node_c, &t.node_a).is_none());
                }
                if limit == 100_000 {
                    let paths = |t: &[RawOpenTriad]| -> HashSet<(String, String, String)> {
                        t.iter()
                            .map(|t| (t.node_a.clone(), t.node_b.clone(), t.node_c.clone()))
                            .collect()
                    };
                    assert_eq!(paths(&fast), paths(&sql), "seed {seed}");
                }
            }
        }
    }

    #[test]
    fn diamond_gaps_found_in_memory_match_the_sql_search() {
        for seed in 1..=12 {
            let (_tmp, store, strength) = random_graph(seed, 30, 5);
            let s = |a: &str, b: &str| strength.get(&(a.to_string(), b.to_string())).copied();
            let sum = |d: &RawDiamondGap| -> f64 {
                [
                    (&d.top, &d.left),
                    (&d.top, &d.right),
                    (&d.left, &d.bottom),
                    (&d.right, &d.bottom),
                ]
                .iter()
                .map(|(a, b)| f64::from(s(a, b).expect("a diamond edge exists")))
                .sum()
            };
            for limit in [0, 1, 5, 20, 100_000] {
                let fast = store.find_diamond_gaps(0.2, limit).unwrap();
                let sql = store.find_diamond_gaps_sql(0.2, limit).unwrap();
                assert_eq!(
                    fast.iter().map(sum).collect::<Vec<_>>(),
                    sql.iter().map(sum).collect::<Vec<_>>(),
                    "seed {seed} limit {limit}"
                );
                for d in &fast {
                    assert!(d.left < d.right);
                    assert_ne!(d.top, d.bottom);
                    assert!(s(&d.left, &d.right).is_none() && s(&d.right, &d.left).is_none());
                    for (a, b) in [
                        (&d.top, &d.left),
                        (&d.top, &d.right),
                        (&d.left, &d.bottom),
                        (&d.right, &d.bottom),
                    ] {
                        assert!(s(a, b).is_some_and(|v| v >= 0.2));
                    }
                }
                if limit == 100_000 {
                    let shapes =
                        |g: &[RawDiamondGap]| -> HashSet<(String, String, String, String)> {
                            g.iter()
                                .map(|d| {
                                    (
                                        d.top.clone(),
                                        d.left.clone(),
                                        d.right.clone(),
                                        d.bottom.clone(),
                                    )
                                })
                                .collect()
                        };
                    assert_eq!(shapes(&fast), shapes(&sql), "seed {seed}");
                }
            }
        }
    }

    /// Times both searches, and a whole detection, on a copy of a live mirror:
    /// `SLOW_STORE_BENCH_DB=/path/to/slow_store.db cargo test --release -- --ignored gap_searches_on_a_mirror`.
    #[test]
    #[ignore]
    fn gap_searches_on_a_mirror() {
        let path = std::env::var("SLOW_STORE_BENCH_DB")
            .expect("SLOW_STORE_BENCH_DB names a slow_store.db");
        let store = SlowStore::open(Path::new(&path)).unwrap();
        let timed = |f: &dyn Fn() -> Vec<f64>| {
            let start = std::time::Instant::now();
            let sums = f();
            (start.elapsed(), sums)
        };
        let triad_sums = |t: Vec<RawOpenTriad>| -> Vec<f64> {
            t.iter()
                .map(|t| f64::from(t.ab_strength) + f64::from(t.bc_strength))
                .collect()
        };
        let (fast, fast_sums) = timed(&|| triad_sums(store.find_open_triads(0.2, 50).unwrap()));
        let (sql, sql_sums) = timed(&|| triad_sums(store.find_open_triads_sql(0.2, 50).unwrap()));
        assert_eq!(fast_sums, sql_sums);
        println!("open triads: in memory {fast:?}, SQL {sql:?}");
        let (fast, fast_count) =
            timed(&|| vec![store.find_diamond_gaps(0.2, 50).unwrap().len() as f64]);
        let (sql, sql_count) =
            timed(&|| vec![store.find_diamond_gaps_sql(0.2, 50).unwrap().len() as f64]);
        assert_eq!(fast_count, sql_count);
        println!("diamonds: in memory {fast:?}, SQL {sql:?}");
        let start = std::time::Instant::now();
        let result = crate::memory::gap_topology::GapDetector::detect(
            &store,
            &crate::memory::gap_topology::GapDetectionConfig::default(),
        )
        .unwrap();
        println!(
            "whole detection: {:?}, {} gaps {:?}",
            start.elapsed(),
            result.gaps.len(),
            result.type_counts
        );
    }

    #[test]
    fn sync_mirrors_only_edges_between_entities() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        let a = test_entity("Alice");
        let b = test_entity("Bob");
        let gone = test_entity("Dave");
        let kept = test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::WorksWith);
        let dangling = test_edge(
            a.uuid,
            gone.uuid,
            crate::graph_memory::RelationType::WorksWith,
        );
        // record_memory_coactivation stores memory ids in from_entity/to_entity;
        // an edge it wrote before created_by existed reads back as CoOccurrence.
        let mut co_retrieved = test_edge(
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
            crate::graph_memory::RelationType::CoRetrieved,
        );
        co_retrieved.created_by = EdgeSource::Coactivation;
        let older_co_retrieved = test_edge(
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
            crate::graph_memory::RelationType::CoRetrieved,
        );

        let stats = store
            .sync_from_graph(&[a, b], &[kept, dangling, co_retrieved, older_co_retrieved])
            .expect("an edge whose endpoint is not an entity must not roll back the sync");
        assert_eq!(stats.entities_upserted, 2);
        assert_eq!(stats.edges_upserted, 1);
        assert_eq!(stats.edges_between_memories, 2);
        assert_eq!(stats.edges_dangling, 1);
        assert_eq!(store.entity_count().unwrap(), 2);
        assert_eq!(store.edge_count().unwrap(), 1);
    }

    #[test]
    fn sync_purges_entities_dropped_from_the_graph() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        let a = test_entity("Alice");
        let b = test_entity("Bob");
        let c = test_entity("Carol");
        let carol_uuid = c.uuid.to_string();
        store
            .sync_from_graph(&[a.clone(), b.clone(), c], &[])
            .unwrap();
        assert_eq!(store.entity_count().unwrap(), 3);

        // Carol decayed out of the live graph; the next full sync omits her.
        store.sync_from_graph(&[a, b], &[]).unwrap();
        assert_eq!(store.entity_count().unwrap(), 2);
        assert!(
            store
                .get_entity_names(&[carol_uuid.as_str()])
                .unwrap()
                .is_empty(),
            "stale entity must be purged, not retained"
        );
    }

    #[test]
    fn find_star_gaps_counts_inter_spoke_connectivity() {
        use crate::graph_memory::RelationType;
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        let hub = test_entity("Hub");
        let s1 = test_entity("S1");
        let s2 = test_entity("S2");
        let s3 = test_entity("S3");
        // Hub connects to all three spokes; only s1<->s2 connect to each other.
        let edges = vec![
            test_edge(hub.uuid, s1.uuid, RelationType::WorksWith),
            test_edge(hub.uuid, s2.uuid, RelationType::WorksWith),
            test_edge(hub.uuid, s3.uuid, RelationType::WorksWith),
            test_edge(s1.uuid, s2.uuid, RelationType::WorksWith),
        ];
        store
            .sync_from_graph(&[hub.clone(), s1, s2, s3], &edges)
            .unwrap();

        let gaps = store.find_star_gaps(3, 0.9, 10).unwrap();
        assert_eq!(gaps.len(), 1, "the 1/3-connected hub is a star gap");
        let g = &gaps[0];
        assert_eq!(g.hub_name, "Hub");
        assert_eq!(g.spokes.len(), 3);
        assert_eq!(g.possible_edges, 3); // C(3,2)
        assert_eq!(g.missing_edges, 2); // only the s1-s2 pair is connected
    }

    #[test]
    fn entity_lookups_batch_and_decode() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();

        let a = test_entity("Alice");
        let b = test_entity("Bob");
        let mut c = test_entity("Carol");
        c.name_embedding = Some(vec![0.5, -0.25]);
        let (a_id, b_id, c_id) = (a.uuid.to_string(), b.uuid.to_string(), c.uuid.to_string());
        store.sync_from_graph(&[a, b, c], &[]).unwrap();

        // One batched IN query; missing UUIDs simply aren't returned.
        let names = store
            .get_entity_names(&[a_id.as_str(), b_id.as_str(), "missing"])
            .unwrap();
        assert_eq!(names.len(), 2);
        assert_eq!(names.get(&a_id).map(String::as_str), Some("Alice"));
        assert!(names.get("missing").is_none());

        // Only Carol carries an embedding; Alice has none, so it's absent.
        let embs = store
            .load_embeddings(&[c_id.as_str(), a_id.as_str()])
            .unwrap();
        assert_eq!(embs.len(), 1);
        assert_eq!(
            embs.get(&c_id).map(Vec::as_slice),
            Some(&[0.5f32, -0.25][..])
        );

        // Empty input short-circuits.
        assert!(store.get_entity_names(&[]).unwrap().is_empty());
        assert!(store.load_embeddings(&[]).unwrap().is_empty());
    }

    #[test]
    fn read_pool_serves_concurrent_readers() {
        use std::sync::Arc;
        let tmp = NamedTempFile::new().unwrap();
        let store = Arc::new(SlowStore::open(tmp.path()).unwrap());

        let a = test_entity("Alice");
        let b = test_entity("Bob");
        let a_id = a.uuid.to_string();
        store.sync_from_graph(&[a, b], &[]).unwrap();

        // Many readers hit the pool at once: none should deadlock or error, and
        // all observe the committed snapshot. Exercises checkout/return plus
        // several live reader connections concurrently (beyond MAX_IDLE).
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = Arc::clone(&store);
            let id = a_id.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..25 {
                    let names = s.get_entity_names(&[id.as_str()]).unwrap();
                    assert_eq!(names.get(&id).map(String::as_str), Some("Alice"));
                    assert_eq!(s.entity_count().unwrap(), 2);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    /// Rows written before the store had a key are sealed by the one-off, bound to
    /// their memory id exactly as a fresh write is; a dry run only counts them.
    #[test]
    fn plaintext_payloads_written_before_the_key_are_sealed_by_the_one_off() {
        let tmp = NamedTempFile::new().unwrap();
        let raw = |store: &SlowStore| -> Vec<u8> {
            store
                .conn
                .lock()
                .query_row(
                    "SELECT memory_bincode FROM memories WHERE user_id = 'u' AND memory_id = 'm'",
                    [],
                    |r| r.get(0),
                )
                .unwrap()
        };
        {
            let plain = SlowStore::open_with_encryptor(tmp.path(), None).unwrap();
            plain
                .upsert_memory("u", "m", 1, b"snapshot written before the key", 0.5)
                .unwrap();
        }
        let key = || crate::keystore::SecretCryptor::new(zeroize::Zeroizing::new([7u8; 32]));
        assert_eq!(
            reseal_plaintext_payloads(tmp.path(), key(), true).unwrap(),
            (1, 1)
        );
        let store = SlowStore::open_with_encryptor(tmp.path(), Some(key())).unwrap();
        assert_eq!(
            raw(&store),
            b"snapshot written before the key",
            "a dry run writes nothing"
        );
        drop(store);

        assert_eq!(
            reseal_plaintext_payloads(tmp.path(), key(), false).unwrap(),
            (1, 1)
        );
        let store = SlowStore::open_with_encryptor(tmp.path(), Some(key())).unwrap();
        assert!(crate::keystore::SecretCryptor::is_encrypted(&raw(&store)));
        assert_eq!(
            store.maybe_decrypt("m", raw(&store)).unwrap(),
            b"snapshot written before the key"
        );
        drop(store);
        assert_eq!(
            reseal_plaintext_payloads(tmp.path(), key(), false).unwrap(),
            (1, 0),
            "a second run is a no-op"
        );
    }

    #[test]
    fn memory_blob_encrypted_at_rest_when_key_configured() {
        let tmp = NamedTempFile::new().unwrap();
        let enc = crate::keystore::SecretCryptor::new(zeroize::Zeroizing::new([7u8; 32]));
        let store = SlowStore::open_with_encryptor(tmp.path(), Some(enc)).unwrap();

        let plaintext = b"super secret memory bincode payload".to_vec();
        store.upsert_memory("u", "m", 1, &plaintext, 0.5).unwrap();

        // On disk the blob is ENC-marked ciphertext, not the plaintext.
        {
            let conn = store.conn.lock();
            let raw: Vec<u8> = conn
                .query_row(
                    "SELECT memory_bincode FROM memories WHERE user_id = 'u' AND memory_id = 'm'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_ne!(raw, plaintext, "payload must be encrypted on disk");
            assert!(crate::keystore::SecretCryptor::is_encrypted(&raw));
        }

        // The read path decrypts transparently.
        let row = store.get_memory_blob("u", "m").unwrap().unwrap();
        assert_eq!(row.memory_bincode, plaintext);
    }

    #[test]
    fn memory_blob_plaintext_without_key() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open_with_encryptor(tmp.path(), None).unwrap();

        let plaintext = b"not encrypted".to_vec();
        store.upsert_memory("u", "m", 1, &plaintext, 0.5).unwrap();

        let conn = store.conn.lock();
        let raw: Vec<u8> = conn
            .query_row(
                "SELECT memory_bincode FROM memories WHERE user_id = 'u' AND memory_id = 'm'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(raw, plaintext, "no key configured -> stored verbatim");
    }

    #[test]
    fn graph_and_embedding_columns_encrypted_when_toggled() {
        let tmp = NamedTempFile::new().unwrap();
        let enc = crate::keystore::SecretCryptor::new(zeroize::Zeroizing::new([9u8; 32]));
        let toggles = SlowStoreEncrypt {
            payload: true,
            graph: true,
            embeddings: true,
        };
        let store =
            SlowStore::open_with_encryptor_and_toggles(tmp.path(), Some(enc), toggles).unwrap();

        let mut a = test_entity("alice-entity");
        a.summary = "alice private summary".to_string();
        a.name_embedding = Some(vec![0.25, -0.5, 0.75]);
        let b = test_entity("bob-entity");
        let mut edge = test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::WorksWith);
        edge.context = "edge private context".to_string();
        let a_uuid = a.uuid;

        store.sync_from_graph(&[a, b], &[edge]).unwrap();

        // On disk: summary + embedding (entity) and context (edge) are ENC-marked
        // ciphertext; name + relation_type stay plaintext (gap-query inputs).
        {
            let conn = store.conn.lock();
            let (summary_raw, name_raw, emb_raw): (Vec<u8>, String, Vec<u8>) = conn
                .query_row(
                    "SELECT summary, name, embedding FROM entities WHERE uuid = ?1",
                    [a_uuid.to_string()],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .unwrap();
            assert!(
                crate::keystore::SecretCryptor::is_encrypted(&summary_raw),
                "entity summary must be encrypted on disk"
            );
            assert!(
                crate::keystore::SecretCryptor::is_encrypted(&emb_raw),
                "entity embedding must be encrypted on disk"
            );
            assert_eq!(
                name_raw, "alice-entity",
                "entity name stays plaintext (gap-query input)"
            );

            let (ctx_raw, rel_raw): (Vec<u8>, String) = conn
                .query_row(
                    "SELECT context, relation_type FROM edges LIMIT 1",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert!(
                crate::keystore::SecretCryptor::is_encrypted(&ctx_raw),
                "edge context must be encrypted on disk"
            );
            assert!(
                !rel_raw.is_empty(),
                "relation_type stays plaintext + readable"
            );
        }

        // Read path: the embedding decrypts and the name round-trips.
        let all = store.load_all_embeddings().unwrap();
        let alice = all
            .iter()
            .find(|(_, n, _)| n == "alice-entity")
            .expect("alice present after sync");
        assert_eq!(
            alice.2,
            vec![0.25, -0.5, 0.75],
            "embedding round-trips through the encrypted column"
        );
    }

    fn mirror_indexes(store: &SlowStore) -> Vec<String> {
        let conn = store.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT name FROM sqlite_master
                 WHERE type = 'index' AND tbl_name = 'edges' AND sql IS NOT NULL
                 ORDER BY name",
            )
            .unwrap();
        let names = stmt
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<String>>>()
            .unwrap();
        names
    }

    fn leftover_tables(store: &SlowStore) -> usize {
        store
            .conn
            .lock()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'
                 AND name IN ('entities_shadow', 'edges_shadow', 'entities_old', 'edges_old')",
                [],
                |r| r.get(0),
            )
            .unwrap()
    }

    #[test]
    fn a_second_caller_is_skipped_while_a_rebuild_is_in_flight() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        let (a, b) = (test_entity("Alice"), test_entity("Bob"));
        store.sync_from_graph(&[a.clone()], &[]).unwrap();

        let token = store
            .begin_sync(std::time::Duration::ZERO)
            .expect("no rebuild in flight yet");
        assert!(store.begin_sync(std::time::Duration::ZERO).is_none());
        let stats = store.sync_from_graph(&[a.clone(), b.clone()], &[]).unwrap();
        assert!(
            stats.skipped,
            "the second caller serves the existing mirror"
        );
        assert_eq!(store.entity_count().unwrap(), 1);

        token.rebuild(&[a.clone(), b.clone()], &[]).unwrap();
        assert_eq!(store.entity_count().unwrap(), 2);
        assert!(
            store
                .begin_sync(std::time::Duration::from_secs(3600))
                .is_none(),
            "a mirror rebuilt within the TTL is served as it is"
        );
        let next = store.begin_sync(std::time::Duration::ZERO);
        assert!(next.is_some(), "the slot is released when the token drops");
    }

    #[test]
    fn a_rebuild_on_another_thread_turns_other_callers_away() {
        use std::sync::{mpsc, Arc};
        let tmp = NamedTempFile::new().unwrap();
        let store = Arc::new(SlowStore::open(tmp.path()).unwrap());
        let entities: Vec<EntityNode> = (0..3).map(|i| test_entity(&format!("E{i}"))).collect();

        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel::<()>();
        let rebuilder = {
            let store = Arc::clone(&store);
            let entities = entities.clone();
            std::thread::spawn(move || {
                let _token = store.begin_sync(std::time::Duration::ZERO).unwrap();
                let mut first = true;
                store
                    .rebuild_mirror_from(
                        &mut mirror_delta::SliceSource::new(&entities, &[]),
                        &mut || {
                            if std::mem::take(&mut first) {
                                paused_tx.send(()).unwrap();
                                resume_rx.recv().unwrap();
                            }
                        },
                    )
                    .unwrap();
            })
        };
        paused_rx.recv().unwrap();
        let stats = store.sync_from_graph(&entities, &[]).unwrap();
        assert!(stats.skipped);
        assert!(store.begin_sync(std::time::Duration::ZERO).is_none());
        resume_tx.send(()).unwrap();
        rebuilder.join().unwrap();
        assert_eq!(store.entity_count().unwrap(), 3);
        assert!(store.begin_sync(std::time::Duration::ZERO).is_some());
    }

    #[test]
    fn projection_writes_succeed_while_a_rebuild_is_in_progress() {
        use std::sync::{mpsc, Arc};
        let tmp = NamedTempFile::new().unwrap();
        let store = Arc::new(SlowStore::open(tmp.path()).unwrap());
        let old = test_entity("Old");
        store.sync_from_graph(&[old], &[]).unwrap();

        let entities: Vec<EntityNode> = (0..(MIRROR_CHUNK_ROWS + 5))
            .map(|i| test_entity(&format!("E{i}")))
            .collect();
        let edges = vec![test_edge(
            entities[0].uuid,
            entities[1].uuid,
            crate::graph_memory::RelationType::WorksWith,
        )];
        let _token = store.begin_sync(std::time::Duration::ZERO).unwrap();
        let mut writes = 0u64;
        store
            .rebuild_mirror_from(
                &mut mirror_delta::SliceSource::new(&entities, &edges),
                &mut || {
                    // Readers see the old mirror or the new one, never a half-built one.
                    let seen = store.entity_count().unwrap();
                    assert!(seen == 1 || seen == entities.len(), "saw {seen} entities");
                    writes += 1;
                    let (done_tx, done_rx) = mpsc::channel();
                    let writer = Arc::clone(&store);
                    let lsn = writes;
                    std::thread::spawn(move || {
                        let res =
                            writer.upsert_memory("u", &format!("m{lsn}"), lsn, b"payload", 0.5);
                        let _ = done_tx.send(res.map_err(|e| e.to_string()));
                    });
                    let res = done_rx
                        .recv_timeout(std::time::Duration::from_secs(4))
                        .expect("a projection write must not wait on the rebuild");
                    res.expect("projection write succeeds mid-rebuild");
                },
            )
            .unwrap();
        assert!(writes >= 3, "a write between every chunk: {writes}");
        assert_eq!(store.count_memories("u").unwrap(), writes);
        assert_eq!(store.entity_count().unwrap(), entities.len());
        assert_eq!(store.edge_count().unwrap(), 1);
    }

    #[test]
    fn repeated_rebuilds_swap_cleanly_and_reopen_adds_no_indexes() {
        let tmp = NamedTempFile::new().unwrap();
        let (a, b) = (test_entity("Alice"), test_entity("Bob"));
        let pair = [
            test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::WorksWith),
            test_edge(a.uuid, b.uuid, crate::graph_memory::RelationType::PartOf),
        ];
        {
            let store = SlowStore::open(tmp.path()).unwrap();
            assert_eq!(mirror_indexes(&store).len(), EDGE_INDEXES.len());
            for round in 0..3 {
                store
                    .sync_from_graph(&[a.clone(), b.clone()], &pair)
                    .unwrap();
                assert_eq!(
                    mirror_indexes(&store).len(),
                    EDGE_INDEXES.len(),
                    "round {round}"
                );
                assert_eq!(leftover_tables(&store), 0, "round {round}");
                // The pair index of every generation still collapses relations.
                assert_eq!(store.edge_count().unwrap(), 1, "round {round}");
                assert_eq!(store.entity_count().unwrap(), 2, "round {round}");
            }
        }
        let store = SlowStore::open(tmp.path()).unwrap();
        assert_eq!(mirror_indexes(&store).len(), EDGE_INDEXES.len());
        assert_eq!(store.edge_count().unwrap(), 1);
        let fk_violations: usize = store
            .conn
            .lock()
            .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(fk_violations, 0, "edges reference the swapped-in entities");
    }

    #[test]
    fn never_synced_flips_when_the_first_rebuild_starts() {
        let tmp = NamedTempFile::new().unwrap();
        let store = SlowStore::open(tmp.path()).unwrap();
        assert!(store.never_synced());
        store.sync_from_graph(&[], &[]).unwrap();
        assert!(!store.never_synced());
    }
}

#[cfg(test)]
mod rebuild_before;
