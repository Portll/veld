//! Vamana index persistence for instant startup
//!
//! Binary file format for persisting Vamana graph to disk.
//! Uses mmap for zero-copy loading.
//!
//! # File Format (v1)
//!
//! ```text
//! ┌─────────────────────────────────────────┐
//! │ Header (64 bytes)                       │
//! │ ├── magic: [u8; 4] = "VAMA"             │
//! │ ├── version: u32 = 1                    │
//! │ ├── num_vectors: u64                    │
//! │ ├── dimension: u32                      │
//! │ ├── max_degree: u32                     │
//! │ ├── medoid: u32                         │
//! │ ├── distance_metric: u8                 │
//! │ ├── deleted_count: u32                  │
//! │ ├── incremental_inserts: u64            │
//! │ ├── checksum: u64                       │
//! │ └── reserved: [u8; 15]                  │
//! ├─────────────────────────────────────────┤
//! │ Deleted IDs Section                     │
//! │ └── [u32; deleted_count]                │
//! ├─────────────────────────────────────────┤
//! │ Graph Section                           │
//! │ ├── For each node:                      │
//! │ │   ├── neighbor_count: u16             │
//! │ │   └── neighbors: [u32; neighbor_count]│
//! ├─────────────────────────────────────────┤
//! │ Vectors Section (aligned to 64 bytes)   │
//! │ └── [[f32; dimension]; num_vectors]     │
//! └─────────────────────────────────────────┘
//! ```

use anyhow::{anyhow, Result};
use dashmap::DashMap;
use memmap2::Mmap;
use parking_lot::Mutex;
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use tracing::{info, warn};

use super::vamana::{DistanceMetric, VamanaConfig, VamanaIndex, VamanaNode};
use super::vamana_storage::{write_f32s, VectorStorage, CAN_MAP_ROWS};

const MAGIC: [u8; 4] = *b"VAMA";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 64;
const ALIGNMENT: usize = 64;
const MAX_REASONABLE_DIMENSION: usize = 16_384;

/// Header for persisted Vamana index
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
struct VamanaHeader {
    magic: [u8; 4],
    version: u32,
    num_vectors: u64,
    dimension: u32,
    max_degree: u32,
    medoid: u32,
    distance_metric: u8,
    deleted_count: u32,
    incremental_inserts: u64,
    checksum: u64,
    reserved: [u8; 15],
}

impl VamanaHeader {
    fn new(
        num_vectors: usize,
        dimension: usize,
        max_degree: usize,
        medoid: u32,
        distance_metric: DistanceMetric,
        deleted_count: usize,
        incremental_inserts: usize,
    ) -> Self {
        Self {
            magic: MAGIC,
            version: VERSION,
            num_vectors: num_vectors as u64,
            dimension: dimension as u32,
            max_degree: max_degree as u32,
            medoid,
            distance_metric: match distance_metric {
                DistanceMetric::NormalizedDotProduct => 0,
                DistanceMetric::Euclidean => 1,
                DistanceMetric::Cosine => 2,
            },
            deleted_count: deleted_count as u32,
            incremental_inserts: incremental_inserts as u64,
            checksum: 0, // Computed after serialization
            reserved: [0u8; 15],
        }
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut bytes = [0u8; HEADER_SIZE];
        bytes[0..4].copy_from_slice(&self.magic);
        bytes[4..8].copy_from_slice(&self.version.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.num_vectors.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.dimension.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.max_degree.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.medoid.to_le_bytes());
        bytes[28] = self.distance_metric;
        bytes[29..33].copy_from_slice(&self.deleted_count.to_le_bytes());
        bytes[33..41].copy_from_slice(&self.incremental_inserts.to_le_bytes());
        bytes[41..49].copy_from_slice(&self.checksum.to_le_bytes());
        // reserved bytes already 0
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_SIZE {
            return Err(anyhow!("Header too small"));
        }

        let magic: [u8; 4] = bytes[0..4].try_into()?;
        if magic != MAGIC {
            return Err(anyhow!("Invalid magic bytes: {:?}", magic));
        }

        let version = u32::from_le_bytes(bytes[4..8].try_into()?);
        if version != VERSION {
            return Err(anyhow!("Unsupported version: {}", version));
        }

        Ok(Self {
            magic,
            version,
            num_vectors: u64::from_le_bytes(bytes[8..16].try_into()?),
            dimension: u32::from_le_bytes(bytes[16..20].try_into()?),
            max_degree: u32::from_le_bytes(bytes[20..24].try_into()?),
            medoid: u32::from_le_bytes(bytes[24..28].try_into()?),
            distance_metric: bytes[28],
            deleted_count: u32::from_le_bytes(bytes[29..33].try_into()?),
            incremental_inserts: u64::from_le_bytes(bytes[33..41].try_into()?),
            checksum: u64::from_le_bytes(bytes[41..49].try_into()?),
            reserved: [0u8; 15],
        })
    }

    fn distance_metric_enum(&self) -> DistanceMetric {
        match self.distance_metric {
            0 => DistanceMetric::NormalizedDotProduct,
            1 => DistanceMetric::Euclidean,
            2 => DistanceMetric::Cosine,
            _ => DistanceMetric::NormalizedDotProduct,
        }
    }
}

/// FNV-1a over everything after the header.
fn compute_checksum(data: &[u8]) -> u64 {
    let mut hash = Fnv::default();
    hash.update(data);
    hash.0
}

struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Fnv {
    fn update(&mut self, data: &[u8]) {
        for byte in data {
            self.0 ^= *byte as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

/// Writes the bytes after the header, hashing them as they pass.
struct HashingWriter<W: Write> {
    inner: W,
    hash: Fnv,
    written: usize,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hash.update(&buf[..n]);
        self.written += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Sibling temp file a save writes before renaming it over `path`.
fn saving_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".saving");
    PathBuf::from(name)
}

/// One lock per saved path. Two saves of one index share its `.saving` file: the
/// second's truncate pulls the pages out from under the first's mapping, and the
/// process dies of SIGBUS. That killed the redb replica on 2026-10-29, when the
/// shutdown fallback saved the indices a timed-out flush was still saving.
static SAVE_LOCKS: LazyLock<DashMap<PathBuf, Arc<Mutex<()>>>> = LazyLock::new(DashMap::new);

pub(crate) fn save_lock(path: &Path) -> Arc<Mutex<()>> {
    SAVE_LOCKS.entry(path.to_path_buf()).or_default().clone()
}

/// Make a rename in `path`'s directory durable. Directories cannot be opened as files
/// on Windows, where the rename is durable on return.
fn sync_parent_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let dir = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Align offset to boundary
fn align_to(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

fn checked_add(a: usize, b: usize, context: &str) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| anyhow!("Overflow while computing {context}"))
}

fn checked_mul(a: usize, b: usize, context: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow!("Overflow while computing {context}"))
}

fn ensure_available(file_len: usize, offset: usize, bytes: usize, context: &str) -> Result<()> {
    let end = checked_add(offset, bytes, context)?;
    if end > file_len {
        return Err(anyhow!(
            "Persisted Vamana index truncated while reading {context}: need {} bytes at offset {}, file len {}",
            bytes,
            offset,
            file_len
        ));
    }
    Ok(())
}

fn validate_layout(header: &VamanaHeader, file_len: usize) -> Result<(usize, usize, usize)> {
    if file_len < HEADER_SIZE {
        return Err(anyhow!(
            "Persisted Vamana index too small: {} bytes",
            file_len
        ));
    }

    let num_vectors: usize = header
        .num_vectors
        .try_into()
        .map_err(|_| anyhow!("num_vectors does not fit in usize"))?;
    let dimension: usize = header
        .dimension
        .try_into()
        .map_err(|_| anyhow!("dimension does not fit in usize"))?;
    let deleted_count: usize = header
        .deleted_count
        .try_into()
        .map_err(|_| anyhow!("deleted_count does not fit in usize"))?;

    if dimension == 0 || dimension > MAX_REASONABLE_DIMENSION {
        return Err(anyhow!("Invalid persisted Vamana dimension: {}", dimension));
    }

    if deleted_count > num_vectors {
        return Err(anyhow!(
            "Invalid persisted deleted_count {} for {} vectors",
            deleted_count,
            num_vectors
        ));
    }

    let medoid = header.medoid;
    if num_vectors > 0 && medoid as usize >= num_vectors {
        return Err(anyhow!(
            "Invalid persisted medoid {} for {} vectors",
            medoid,
            num_vectors
        ));
    }

    let deleted_section_size = checked_mul(deleted_count, 4, "deleted section size")?;
    let graph_min_section_size = checked_mul(num_vectors, 2, "minimum graph section size")?;
    let graph_offset = checked_add(HEADER_SIZE, deleted_section_size, "graph section offset")?;
    let vectors_offset = align_to(
        checked_add(
            graph_offset,
            graph_min_section_size,
            "minimum vectors offset",
        )?,
        ALIGNMENT,
    );
    let vector_section_size = checked_mul(
        checked_mul(num_vectors, dimension, "vector count × dimension")?,
        4,
        "vector bytes",
    )?;
    let minimum_file_size = checked_add(vectors_offset, vector_section_size, "minimum file size")?;

    if minimum_file_size > file_len {
        return Err(anyhow!(
            "Persisted Vamana layout exceeds file size: need at least {} bytes, file has {}",
            minimum_file_size,
            file_len
        ));
    }

    Ok((num_vectors, dimension, deleted_count))
}

impl VamanaIndex {
    /// Save index to file
    ///
    /// Serializes the entire index (graph + vectors) to a binary file.
    /// Can be loaded back with `load_from_file()`.
    ///
    /// The graph is copied out under the index locks and the vectors are snapshotted (rows
    /// never change once stored, so the snapshot shares them), then the file is written
    /// without the locks: writing a large index takes tens of seconds (77.7 s measured), and
    /// every insert waits on these locks. The bytes stream from the stored rows, never a
    /// flattened copy, to a sibling temp file that is synced, then renamed over `path` and
    /// the directory synced, so a crash or SIGKILL mid-save leaves the previous file whole
    /// instead of a truncated one that forces a rebuild on open. The rows written are then
    /// read from a mapping of the new file instead of the heap. Saves to one path run one at
    /// a time, each snapshotting the index when its turn comes, so the last to finish writes
    /// the newest state.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        let lock = save_lock(path);
        let _saving = lock.lock();
        let start = std::time::Instant::now();

        let (rows, neighbor_counts, neighbors, deleted, medoid, inserts, generation) = {
            let graph = self.graph.read();
            let vectors = self.vectors.read();
            let deleted_ids = self.deleted_ids.read();
            // Read before any state: a change bumps the generation after it lands, so every
            // change up to this generation is in what is read below.
            let generation = self.generation.load(Ordering::Acquire);
            let num_vectors = self.num_vectors.load(Ordering::Acquire);
            let nodes = graph.get(..num_vectors).ok_or_else(|| {
                anyhow!(
                    "Vamana graph holds {} nodes for {num_vectors} vectors",
                    graph.len()
                )
            })?;
            if vectors.dimension() != self.config.dimension {
                return Err(anyhow!(
                    "Vamana storage is {}d, the index {}d",
                    vectors.dimension(),
                    self.config.dimension
                ));
            }
            let rows = vectors.snapshot(num_vectors)?;
            let neighbor_counts: Vec<u16> = nodes
                .iter()
                .map(|node| node.neighbors.len() as u16)
                .collect();
            let neighbors: Vec<u32> = nodes
                .iter()
                .flat_map(|node| node.neighbors.iter().copied())
                .collect();
            let mut deleted: Vec<u32> = deleted_ids.iter().copied().collect();
            deleted.sort_unstable();
            (
                rows,
                neighbor_counts,
                neighbors,
                deleted,
                *self.medoid.read(),
                self.incremental_inserts.load(Ordering::Acquire),
                generation,
            )
        };
        let num_vectors = rows.len();
        let dimension = self.config.dimension;

        let mut header = VamanaHeader::new(
            num_vectors,
            dimension,
            self.config.max_degree,
            medoid,
            self.config.distance_metric,
            deleted.len(),
            inserts,
        );

        let deleted_section_size = deleted.len() * 4;
        let graph_section_size = neighbor_counts.len() * 2 + neighbors.len() * 4;
        let vectors_offset = align_to(
            HEADER_SIZE + deleted_section_size + graph_section_size,
            ALIGNMENT,
        );
        let total_size = vectors_offset + num_vectors * dimension * 4;

        let tmp_path = saving_path(path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        let written = (|| -> Result<()> {
            let mut buffered = BufWriter::with_capacity(1 << 20, &file);
            buffered.write_all(&[0u8; HEADER_SIZE])?;
            let mut out = HashingWriter {
                inner: buffered,
                hash: Fnv::default(),
                written: HEADER_SIZE,
            };
            for &id in &deleted {
                out.write_all(&id.to_le_bytes())?;
            }
            let mut next = 0usize;
            for &count in &neighbor_counts {
                out.write_all(&count.to_le_bytes())?;
                for &neighbor in &neighbors[next..next + count as usize] {
                    out.write_all(&neighbor.to_le_bytes())?;
                }
                next += count as usize;
            }
            out.write_all(&vec![0u8; vectors_offset - out.written])?;
            for segment in rows.segments() {
                write_f32s(&mut out, segment)?;
            }
            if out.written != total_size {
                return Err(anyhow!(
                    "Vamana save wrote {} bytes, the layout needs {total_size}",
                    out.written
                ));
            }
            header.checksum = out.hash.0;
            let mut buffered = out.inner;
            buffered.seek(SeekFrom::Start(0))?;
            buffered.write_all(&header.to_bytes())?;
            buffered.flush()?;
            drop(buffered);
            file.sync_all()?;
            Ok(())
        })();
        if let Err(e) = written.and_then(|()| {
            std::fs::rename(&tmp_path, path)?;
            sync_parent_dir(path)
        }) {
            drop(file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        self.saved_generation.store(generation, Ordering::Release);

        if CAN_MAP_ROWS && num_vectors > 0 {
            // SAFETY: the file was written and synced above, and is only ever replaced by a
            // rename, never rewritten in place.
            let remapped = unsafe { Mmap::map(&file) }
                .map_err(anyhow::Error::from)
                .and_then(|map| {
                    self.vectors
                        .write()
                        .rebase(&rows, Arc::new(map), vectors_offset)
                });
            match remapped {
                Ok(true) => {}
                Ok(false) => {
                    info!("Vamana vectors were replaced during the save; they stay where they are")
                }
                Err(e) => {
                    warn!("Vamana vectors stay on the heap: mapping the saved file failed: {e:#}")
                }
            }
        }

        info!(
            "Saved Vamana index: {} vectors, {} bytes in {:?}",
            num_vectors,
            total_size,
            start.elapsed()
        );

        Ok(())
    }

    /// Load index from file
    ///
    /// The vectors are read in place from a read-only mapping of the file, so they cost page
    /// cache the OS can drop rather than heap; vectors added later go to the heap.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let start = std::time::Instant::now();

        if !path.exists() {
            return Err(anyhow!("Index file not found: {:?}", path));
        }

        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        ensure_available(mmap.len(), 0, HEADER_SIZE, "header")?;

        // Read header
        let header = VamanaHeader::from_bytes(&mmap[..HEADER_SIZE])?;
        let (num_vectors, dimension, deleted_count) = validate_layout(&header, mmap.len())?;

        // Verify checksum
        let stored_checksum = header.checksum;
        let computed_checksum = compute_checksum(&mmap[HEADER_SIZE..]);
        if stored_checksum != computed_checksum {
            return Err(anyhow!(
                "Checksum mismatch: stored={}, computed={}",
                stored_checksum,
                computed_checksum
            ));
        }

        // Read deleted IDs
        let mut offset = HEADER_SIZE;
        let mut deleted_ids = HashSet::with_capacity(deleted_count);
        for _ in 0..deleted_count {
            ensure_available(mmap.len(), offset, 4, "deleted id")?;
            let id = u32::from_le_bytes(mmap[offset..offset + 4].try_into()?);
            deleted_ids.insert(id);
            offset += 4;
        }

        // Read graph
        let mut graph = Vec::with_capacity(num_vectors);
        for node_id in 0..num_vectors {
            ensure_available(mmap.len(), offset, 2, "graph neighbor count")?;
            let count = u16::from_le_bytes(mmap[offset..offset + 2].try_into()?) as usize;
            offset += 2;
            if count > num_vectors {
                return Err(anyhow!(
                    "Invalid persisted neighbor count {} for node {} (num_vectors={})",
                    count,
                    node_id,
                    num_vectors
                ));
            }
            ensure_available(
                mmap.len(),
                offset,
                checked_mul(count, 4, "graph neighbor bytes")?,
                "graph neighbors",
            )?;
            let mut neighbors = Vec::with_capacity(count);
            for _ in 0..count {
                let neighbor = u32::from_le_bytes(mmap[offset..offset + 4].try_into()?);
                neighbors.push(neighbor);
                offset += 4;
            }
            graph.push(VamanaNode {
                id: node_id as u32,
                neighbors,
            });
        }

        // Calculate vectors offset (aligned)
        let vectors_offset = align_to(offset, ALIGNMENT);
        let vector_section_size = checked_mul(
            checked_mul(num_vectors, dimension, "vector count × dimension")?,
            4,
            "vector bytes",
        )?;
        ensure_available(
            mmap.len(),
            vectors_offset,
            vector_section_size,
            "vector section",
        )?;

        let map = Arc::new(mmap);
        let vectors = if CAN_MAP_ROWS {
            VectorStorage::mapped(dimension, map, vectors_offset, num_vectors)?
        } else {
            VectorStorage::from_le_bytes(
                dimension,
                &map[vectors_offset..vectors_offset + vector_section_size],
                num_vectors,
            )?
        };

        let config = VamanaConfig {
            max_degree: header.max_degree as usize,
            search_list_size: 75, // Default, not persisted
            alpha: 1.2,           // Default, not persisted
            dimension,
            use_mmap: false,
            distance_metric: header.distance_metric_enum(),
        };

        let index = VamanaIndex {
            config,
            graph: std::sync::Arc::new(parking_lot::RwLock::new(graph)),
            vectors: std::sync::Arc::new(parking_lot::RwLock::new(vectors)),
            medoid: std::sync::Arc::new(parking_lot::RwLock::new(header.medoid)),
            num_vectors: std::sync::atomic::AtomicUsize::new(num_vectors),
            storage_path: Some(path.to_path_buf()),
            incremental_inserts: std::sync::atomic::AtomicUsize::new(
                header.incremental_inserts as usize,
            ),
            rebuilding: std::sync::atomic::AtomicBool::new(false),
            deleted_ids: std::sync::Arc::new(parking_lot::RwLock::new(deleted_ids)),
            exact_search_max: super::vamana::EXACT_SEARCH_MAX_VECTORS,
            generation: AtomicU64::new(0),
            saved_generation: AtomicU64::new(0),
        };

        info!(
            "Loaded Vamana index: {} vectors in {:?}",
            num_vectors,
            start.elapsed()
        );

        Ok(index)
    }

    /// Check if a persisted index exists and is valid
    pub fn index_file_exists(path: &Path) -> bool {
        if !path.exists() {
            return false;
        }

        // Try to read and validate header
        if let Ok(file) = File::open(path) {
            let mut header_bytes = [0u8; HEADER_SIZE];
            let mut reader = BufReader::new(file);
            if reader.read_exact(&mut header_bytes).is_ok() {
                return VamanaHeader::from_bytes(&header_bytes).is_ok();
            }
        }
        false
    }

    /// Verify index file integrity without fully loading
    pub fn verify_index_file(path: &Path) -> Result<bool> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < HEADER_SIZE {
            return Ok(false);
        }

        let header = VamanaHeader::from_bytes(&mmap[..HEADER_SIZE])?;
        if validate_layout(&header, mmap.len()).is_err() {
            return Ok(false);
        }
        let stored_checksum = header.checksum;
        let computed_checksum = compute_checksum(&mmap[HEADER_SIZE..]);

        Ok(stored_checksum == computed_checksum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memmap2::MmapMut;
    use tempfile::tempdir;

    #[test]
    fn test_save_and_load() {
        let temp_dir = tempdir().unwrap();
        let index_path = temp_dir.path().join("test.vamana");

        // Create index with some vectors (disable mmap for test)
        let config = VamanaConfig {
            dimension: 4,
            max_degree: 8,
            use_mmap: false,
            ..Default::default()
        };
        let mut index = VamanaIndex::new(config).unwrap();

        let vectors = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.5, 0.5, 0.0, 0.0],
        ];
        index.build(vectors.clone()).unwrap();

        // Save
        index.save_to_file(&index_path).unwrap();
        assert!(index_path.exists());

        // Verify
        assert!(VamanaIndex::verify_index_file(&index_path).unwrap());

        // Load
        let loaded = VamanaIndex::load_from_file(&index_path).unwrap();
        assert_eq!(loaded.len(), 5);

        // Search should work
        let query = vec![1.0, 0.0, 0.0, 0.0];
        let results = loaded.search(&query, 3).unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].0, 0); // Should find vector 0 first
    }

    #[test]
    fn test_checksum_detects_corruption() {
        let temp_dir = tempdir().unwrap();
        let index_path = temp_dir.path().join("corrupt.vamana");

        // Create and save index (disable mmap for test)
        let config = VamanaConfig {
            dimension: 4,
            use_mmap: false,
            ..Default::default()
        };
        let mut index = VamanaIndex::new(config).unwrap();
        index
            .build(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]])
            .unwrap();
        index.save_to_file(&index_path).unwrap();

        // Corrupt the file
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&index_path)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        mmap[HEADER_SIZE + 10] ^= 0xFF; // Flip some bits
        mmap.flush().unwrap();

        // Verify should fail
        assert!(!VamanaIndex::verify_index_file(&index_path).unwrap());
    }

    #[test]
    fn test_header_serialization() {
        let header = VamanaHeader::new(
            1000,
            384,
            32,
            42,
            DistanceMetric::NormalizedDotProduct,
            5,
            100,
        );

        let bytes = header.to_bytes();
        let restored = VamanaHeader::from_bytes(&bytes).unwrap();

        // Copy values to avoid packed struct reference issues
        let num_vectors = restored.num_vectors;
        let dimension = restored.dimension;
        let max_degree = restored.max_degree;
        let medoid = restored.medoid;
        let deleted_count = restored.deleted_count;
        let incremental_inserts = restored.incremental_inserts;

        assert_eq!(num_vectors, 1000);
        assert_eq!(dimension, 384);
        assert_eq!(max_degree, 32);
        assert_eq!(medoid, 42);
        assert_eq!(deleted_count, 5);
        assert_eq!(incremental_inserts, 100);
    }

    #[test]
    fn test_rejects_invalid_layout_before_allocation() {
        let temp_dir = tempdir().unwrap();
        let index_path = temp_dir.path().join("invalid-layout.vamana");

        let mut header = VamanaHeader::new(
            1_000_000,
            384,
            32,
            0,
            DistanceMetric::NormalizedDotProduct,
            0,
            0,
        );
        header.checksum = compute_checksum(&[]);
        std::fs::write(&index_path, header.to_bytes()).unwrap();

        assert!(!VamanaIndex::verify_index_file(&index_path).unwrap());
        assert!(VamanaIndex::load_from_file(&index_path).is_err());
    }
    #[test]
    fn a_save_replaces_the_previous_file_whole_and_leaves_no_temp() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        let config = VamanaConfig {
            dimension: 4,
            max_degree: 8,
            use_mmap: false,
            ..Default::default()
        };
        let axes = |n: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|i| {
                    let mut v = vec![0.1; 4];
                    v[i % 4] = 1.0 + i as f32;
                    v
                })
                .collect()
        };
        let mut first = VamanaIndex::new(config.clone()).unwrap();
        first.build(axes(3)).unwrap();
        first.save_to_file(&path).unwrap();

        // What a save killed before its rename leaves beside the live file.
        std::fs::write(saving_path(&path), b"half-written").unwrap();
        assert_eq!(VamanaIndex::load_from_file(&path).unwrap().len(), 3);

        let mut second = VamanaIndex::new(config).unwrap();
        second.build(axes(5)).unwrap();
        second.save_to_file(&path).unwrap();
        assert_eq!(VamanaIndex::load_from_file(&path).unwrap().len(), 5);
        assert!(!saving_path(&path).exists());
    }

    #[test]
    fn saves_of_one_index_running_at_once_each_finish_whole() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        let dimension = 32;
        let mut index = VamanaIndex::new(VamanaConfig {
            dimension,
            max_degree: 16,
            use_mmap: false,
            ..Default::default()
        })
        .unwrap();
        let vectors: Vec<Vec<f32>> = (0..1_000)
            .map(|i| {
                (0..dimension)
                    .map(|j| ((i * 31 + j * 17) % 97) as f32 / 97.0 + 0.01)
                    .collect()
            })
            .collect();
        index.build(vectors).unwrap();

        // The shape of the 2026-10-29 shutdown: a flush still saving every tenant's
        // index when the fallback pass started saving the same ones.
        let failures: Vec<String> = std::thread::scope(|scope| {
            let savers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        (0..25)
                            .filter_map(|_| index.save_to_file(&path).err())
                            .map(|e| e.to_string())
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            savers
                .into_iter()
                .flat_map(|saver| saver.join().unwrap())
                .collect()
        });

        assert!(
            failures.is_empty(),
            "overlapping saves failed: {failures:?}"
        );
        assert!(VamanaIndex::verify_index_file(&path).unwrap());
        assert_eq!(VamanaIndex::load_from_file(&path).unwrap().len(), 1_000);
        assert!(!saving_path(&path).exists());
    }

    fn spread(n: usize, dimension: usize, seed: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                let v: Vec<f32> = (0..dimension)
                    .map(|j| (((i + seed) * 31 + j * 17) % 97) as f32 / 97.0 + 0.01)
                    .collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / norm).collect()
            })
            .collect()
    }

    fn built(n: usize, dimension: usize) -> VamanaIndex {
        let mut index = VamanaIndex::new(VamanaConfig {
            dimension,
            max_degree: 8,
            use_mmap: false,
            ..Default::default()
        })
        .unwrap();
        index.build(spread(n, dimension, 0)).unwrap();
        index
    }

    #[test]
    fn a_loaded_index_reads_its_vectors_from_the_file_not_the_heap() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        let index = built(40, 8);
        index.save_to_file(&path).unwrap();

        let loaded = VamanaIndex::load_from_file(&path).unwrap();
        let expected = if CAN_MAP_ROWS { 40 } else { 0 };
        assert_eq!(loaded.vectors.read().mapped_rows(), expected);
        assert_eq!(loaded.extract_all_vectors(), index.extract_all_vectors());
        let query = index.vector(7).unwrap();
        assert_eq!(loaded.search(&query, 1).unwrap()[0].0, 7);
    }

    #[test]
    fn vectors_added_after_a_load_go_to_the_heap_behind_the_mapped_ones() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        built(30, 8).save_to_file(&path).unwrap();

        let mut loaded = VamanaIndex::load_from_file(&path).unwrap();
        let added = spread(5, 8, 1_000);
        for vector in &added {
            loaded.add_vector(vector.clone()).unwrap();
        }
        let storage = loaded.vectors.read();
        assert_eq!(storage.len(), 35);
        assert_eq!(storage.mapped_rows(), if CAN_MAP_ROWS { 30 } else { 0 });
        assert_eq!(storage.row(32).unwrap(), added[2].as_slice());
    }

    #[test]
    fn a_save_from_mapped_and_heap_rows_round_trips_byte_for_byte_and_maps_what_it_wrote() {
        let temp_dir = tempdir().unwrap();
        let first = temp_dir.path().join("first.vamana");
        let second = temp_dir.path().join("second.vamana");
        let third = temp_dir.path().join("third.vamana");
        built(50, 8).save_to_file(&first).unwrap();

        let mut index = VamanaIndex::load_from_file(&first).unwrap();
        for vector in spread(1_100, 8, 500) {
            index.add_vector(vector).unwrap();
        }
        for id in [3, 17, 1_040] {
            index.mark_deleted(id);
        }
        let expected = index.extract_all_vectors();
        index.save_to_file(&second).unwrap();
        assert!(VamanaIndex::verify_index_file(&second).unwrap());
        if CAN_MAP_ROWS {
            assert_eq!(
                index.vectors.read().mapped_rows(),
                1_150,
                "every row saved is read from the new file"
            );
        }
        assert_eq!(index.extract_all_vectors(), expected);

        let reloaded = VamanaIndex::load_from_file(&second).unwrap();
        assert_eq!(reloaded.extract_all_vectors(), expected);
        assert_eq!(reloaded.deleted_count(), 3);
        reloaded.save_to_file(&third).unwrap();
        assert_eq!(
            std::fs::read(&second).unwrap(),
            std::fs::read(&third).unwrap(),
            "a loaded index saves the bytes it was loaded from"
        );
    }

    #[test]
    fn a_mapping_of_a_replaced_file_keeps_reading_its_rows() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        built(20, 8).save_to_file(&path).unwrap();
        let mapped = VamanaIndex::load_from_file(&path).unwrap();
        let before = mapped.extract_all_vectors();

        built(60, 8).save_to_file(&path).unwrap();
        assert_eq!(mapped.extract_all_vectors(), before);
        assert_eq!(VamanaIndex::load_from_file(&path).unwrap().len(), 60);
    }

    #[test]
    fn only_a_change_since_the_last_save_or_load_leaves_unsaved_changes() {
        let temp_dir = tempdir().unwrap();
        let path = temp_dir.path().join("index.vamana");
        let mut index = built(20, 8);
        assert!(index.has_unsaved_changes(), "a built index was never saved");
        index.save_to_file(&path).unwrap();
        assert!(!index.has_unsaved_changes());

        index.mark_deleted(4);
        assert!(index.has_unsaved_changes(), "a delete is a change");
        index.save_to_file(&path).unwrap();
        index.mark_deleted(4);
        assert!(
            !index.has_unsaved_changes(),
            "deleting a deleted id changes nothing"
        );
        index.add_vector(spread(1, 8, 99).remove(0)).unwrap();
        assert!(index.has_unsaved_changes(), "an insert is a change");

        let loaded = VamanaIndex::load_from_file(&path).unwrap();
        assert!(
            !loaded.has_unsaved_changes(),
            "a loaded index matches its file"
        );
        loaded.reset_incremental_counter();
        assert!(
            loaded.has_unsaved_changes(),
            "the insert counter is saved too"
        );
    }

    /// A version 1 file written field by field from the layout in this module's docs, as
    /// every release before mapped loads wrote it.
    fn hand_written_v1(path: &Path) -> (Vec<Vec<f32>>, Vec<Vec<u32>>, Vec<u32>) {
        let dimension = 3usize;
        let vectors: Vec<Vec<f32>> = (0..4)
            .map(|i| (0..dimension).map(|j| (i * 10 + j) as f32 + 0.5).collect())
            .collect();
        let neighbors: Vec<Vec<u32>> = vec![vec![1, 2], vec![0], vec![3, 0, 1], vec![]];
        let deleted = vec![1u32, 3];

        let mut body = Vec::new();
        for id in &deleted {
            body.extend_from_slice(&id.to_le_bytes());
        }
        for node in &neighbors {
            body.extend_from_slice(&(node.len() as u16).to_le_bytes());
            for n in node {
                body.extend_from_slice(&n.to_le_bytes());
            }
        }
        let vectors_offset = align_to(HEADER_SIZE + body.len(), ALIGNMENT);
        body.resize(vectors_offset - HEADER_SIZE, 0);
        for v in &vectors {
            for x in v {
                body.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mut header = VamanaHeader::new(
            vectors.len(),
            dimension,
            8,
            2,
            DistanceMetric::Euclidean,
            deleted.len(),
            7,
        );
        header.checksum = compute_checksum(&body);
        let mut file = header.to_bytes().to_vec();
        file.extend_from_slice(&body);
        std::fs::write(path, file).unwrap();
        (vectors, neighbors, deleted)
    }

    #[test]
    fn a_version_1_file_loads_and_saves_back_to_the_same_bytes() {
        let temp_dir = tempdir().unwrap();
        let old = temp_dir.path().join("old.vamana");
        let resaved = temp_dir.path().join("resaved.vamana");
        let (vectors, neighbors, deleted) = hand_written_v1(&old);

        assert!(VamanaIndex::verify_index_file(&old).unwrap());
        let index = VamanaIndex::load_from_file(&old).unwrap();
        assert_eq!(index.extract_all_vectors(), vectors);
        let graph: Vec<Vec<u32>> = index
            .graph
            .read()
            .iter()
            .map(|node| node.neighbors.clone())
            .collect();
        assert_eq!(graph, neighbors);
        let mut loaded_deleted: Vec<u32> = index.deleted_ids.read().iter().copied().collect();
        loaded_deleted.sort_unstable();
        assert_eq!(loaded_deleted, deleted);
        assert_eq!(*index.medoid.read(), 2);
        assert_eq!(index.incremental_insert_count(), 7);
        assert_eq!(index.config.distance_metric, DistanceMetric::Euclidean);

        index.save_to_file(&resaved).unwrap();
        assert_eq!(
            std::fs::read(&old).unwrap(),
            std::fs::read(&resaved).unwrap()
        );
    }
}
