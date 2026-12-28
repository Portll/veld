//! Row storage for the Vamana index: a read-only mapping of the rows a load or a save left
//! on disk, then fixed-size heap chunks for the rows added since.
//!
//! Mapped rows are clean file-backed pages the OS can drop and read again; heap rows are
//! anonymous memory it can only swap. Rows never change once pushed, so a save writes a
//! snapshot without holding the index locks, then maps the file it wrote in place of the
//! rows that snapshot covered.

use anyhow::{anyhow, bail, Result};
use memmap2::Mmap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// One allocation per 1,024 rows instead of one per row: mimalloc rounds a 16 KiB row
/// (4,096 dimensions) up to a 20 KiB block, 25% over the data.
pub(crate) const CHUNK_ROWS: usize = 1024;

/// The file holds little-endian f32, read in place only on a little-endian host. Windows
/// cannot rename a file over one that is mapped, which every save does.
pub(crate) const CAN_MAP_ROWS: bool = cfg!(all(unix, target_endian = "little"));

static NEXT_LINEAGE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct MappedRows {
    map: Arc<Mmap>,
    offset: usize,
    rows: usize,
}

impl MappedRows {
    fn new(map: Arc<Mmap>, offset: usize, rows: usize, dimension: usize) -> Result<Self> {
        if !CAN_MAP_ROWS {
            bail!("vector rows cannot be read in place on this platform");
        }
        let end = rows
            .checked_mul(dimension)
            .and_then(|floats| floats.checked_mul(4))
            .and_then(|bytes| bytes.checked_add(offset))
            .ok_or_else(|| anyhow!("mapped vector section size overflows"))?;
        if end > map.len() {
            bail!(
                "mapped vector section [{offset}..{end}) exceeds the file ({} bytes)",
                map.len()
            );
        }
        if map
            .as_ptr()
            .wrapping_add(offset)
            .align_offset(std::mem::align_of::<f32>())
            != 0
        {
            bail!("mapped vector section at offset {offset} is not f32-aligned");
        }
        Ok(Self { map, offset, rows })
    }

    fn floats(&self, dimension: usize) -> &[f32] {
        let len = self.rows * dimension;
        let bytes = &self.map[self.offset..self.offset + len * 4];
        // SAFETY: `new` checked that the range lies inside the map and starts f32-aligned.
        // Every bit pattern is a valid f32, and CAN_MAP_ROWS guarantees the file's byte
        // order is the host's. Saves never rewrite a file in place (they rename a new one
        // over it), so the mapped pages hold what was checked.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), len) }
    }
}

pub(crate) struct VectorStorage {
    dimension: usize,
    len: usize,
    /// Changes when the rows are replaced wholesale, so a save can tell its snapshot still
    /// describes the rows it would map.
    lineage: u64,
    mapped: Option<MappedRows>,
    chunks: Vec<Arc<Vec<f32>>>,
    tail: Vec<f32>,
}

impl Default for VectorStorage {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VectorStorage {
    pub(crate) fn new(dimension: usize) -> Self {
        Self {
            dimension,
            len: 0,
            lineage: NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed),
            mapped: None,
            chunks: Vec::new(),
            tail: Vec::new(),
        }
    }

    /// Takes the rows one at a time, so peak memory stays near the input's.
    pub(crate) fn from_rows(dimension: usize, rows: Vec<Vec<f32>>) -> Result<Self> {
        let mut storage = Self::new(dimension);
        for row in rows {
            storage.push(&row)?;
        }
        Ok(storage)
    }

    /// `rows` rows of `dimension` little-endian f32, copied onto the heap.
    pub(crate) fn from_le_bytes(dimension: usize, bytes: &[u8], rows: usize) -> Result<Self> {
        let row_bytes = dimension
            .checked_mul(4)
            .ok_or_else(|| anyhow!("vector row size overflows"))?;
        let needed = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow!("vector section size overflows"))?;
        if bytes.len() < needed || (dimension == 0 && rows > 0) {
            bail!(
                "vector section holds {} bytes, {rows} rows of {dimension} need {needed}",
                bytes.len()
            );
        }
        let mut storage = Self::new(dimension);
        let mut row = vec![0f32; dimension];
        for raw in bytes[..needed].chunks_exact(row_bytes.max(1)).take(rows) {
            for (value, le) in row.iter_mut().zip(raw.as_chunks::<4>().0) {
                *value = f32::from_le_bytes(*le);
            }
            storage.push(&row)?;
        }
        Ok(storage)
    }

    /// `rows` rows of `dimension` little-endian f32 at byte `offset` of `map`, read in place.
    pub(crate) fn mapped(
        dimension: usize,
        map: Arc<Mmap>,
        offset: usize,
        rows: usize,
    ) -> Result<Self> {
        let mut storage = Self::new(dimension);
        if rows > 0 {
            storage.mapped = Some(MappedRows::new(map, offset, rows, dimension)?);
        }
        storage.len = rows;
        Ok(storage)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    /// Rows read from a mapped file; the rest are on the heap.
    pub(crate) fn mapped_rows(&self) -> usize {
        self.mapped.as_ref().map_or(0, |m| m.rows)
    }

    #[inline]
    pub(crate) fn row(&self, id: usize) -> Option<&[f32]> {
        if id >= self.len {
            return None;
        }
        let dim = self.dimension;
        let mapped_rows = self.mapped_rows();
        if id < mapped_rows {
            let floats = self.mapped.as_ref()?.floats(dim);
            return floats.get(id * dim..(id + 1) * dim);
        }
        let heap_id = id - mapped_rows;
        let (chunk, within) = (heap_id / CHUNK_ROWS, heap_id % CHUNK_ROWS);
        let rows = self.chunks.get(chunk).map_or(&self.tail, |c| c.as_ref());
        rows.get(within * dim..(within + 1) * dim)
    }

    pub(crate) fn rows(&self) -> impl Iterator<Item = &[f32]> {
        (0..self.len).filter_map(|id| self.row(id))
    }

    pub(crate) fn to_rows(&self) -> Vec<Vec<f32>> {
        self.rows().map(<[f32]>::to_vec).collect()
    }

    pub(crate) fn push(&mut self, row: &[f32]) -> Result<()> {
        if self.dimension == 0 || row.len() != self.dimension {
            bail!(
                "vector dimension {} does not match storage dimension {}",
                row.len(),
                self.dimension
            );
        }
        let chunk_floats = CHUNK_ROWS * self.dimension;
        if self.tail.len() == self.tail.capacity() {
            let grow = self
                .tail
                .capacity()
                .max(16 * self.dimension)
                .min(chunk_floats - self.tail.len());
            self.tail.reserve_exact(grow);
        }
        self.tail.extend_from_slice(row);
        self.len += 1;
        if self.tail.len() == chunk_floats {
            self.chunks.push(Arc::new(std::mem::take(&mut self.tail)));
        }
        Ok(())
    }

    /// The first `rows` rows as they stand. Mapped rows and full chunks are shared; only the
    /// open chunk is copied.
    pub(crate) fn snapshot(&self, rows: usize) -> Result<VectorSnapshot> {
        if rows > self.len {
            bail!(
                "snapshot of {rows} rows asked of storage holding {}",
                self.len
            );
        }
        Ok(VectorSnapshot {
            lineage: self.lineage,
            dimension: self.dimension,
            len: rows,
            mapped: self.mapped.clone(),
            chunks: self.chunks.clone(),
            tail: self.tail.clone(),
        })
    }

    /// Read the rows `saved` covered from `map`, the file `saved` was written to, and drop the
    /// copies those rows replace; rows pushed after the snapshot stay on the heap. False, with
    /// nothing changed, when the rows were replaced wholesale since the snapshot.
    pub(crate) fn rebase(
        &mut self,
        saved: &VectorSnapshot,
        map: Arc<Mmap>,
        offset: usize,
    ) -> Result<bool> {
        if self.lineage != saved.lineage || self.dimension != saved.dimension {
            return Ok(false);
        }
        if self.len < saved.len {
            bail!(
                "storage shrank from {} to {} rows without being replaced",
                saved.len,
                self.len
            );
        }
        let mut rebased = Self::mapped(self.dimension, map, offset, saved.len)?;
        rebased.lineage = self.lineage;
        for id in saved.len..self.len {
            let row = self
                .row(id)
                .ok_or_else(|| anyhow!("row {id} missing while rebasing"))?;
            rebased.push(row)?;
        }
        *self = rebased;
        Ok(true)
    }
}

/// The first rows of a `VectorStorage` at one instant, readable without its lock.
pub(crate) struct VectorSnapshot {
    lineage: u64,
    dimension: usize,
    len: usize,
    mapped: Option<MappedRows>,
    chunks: Vec<Arc<Vec<f32>>>,
    tail: Vec<f32>,
}

impl VectorSnapshot {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The snapshot's rows in order, as contiguous runs of floats.
    pub(crate) fn segments(&self) -> impl Iterator<Item = &[f32]> {
        let mut remaining = self.len * self.dimension;
        self.mapped
            .as_ref()
            .map(|m| m.floats(self.dimension))
            .into_iter()
            .chain(self.chunks.iter().map(|c| c.as_slice()))
            .chain(std::iter::once(self.tail.as_slice()))
            .map(move |segment| {
                let take = segment.len().min(remaining);
                remaining -= take;
                &segment[..take]
            })
            .filter(|segment| !segment.is_empty())
    }
}

/// Write `floats` as little-endian bytes.
pub(crate) fn write_f32s(out: &mut impl Write, floats: &[f32]) -> std::io::Result<()> {
    if cfg!(target_endian = "little") {
        // SAFETY: f32 has no padding and u8 no alignment, so its bytes are readable as u8.
        let bytes = unsafe {
            std::slice::from_raw_parts(floats.as_ptr().cast::<u8>(), std::mem::size_of_val(floats))
        };
        return out.write_all(bytes);
    }
    for value in floats {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(dim: usize, seed: usize) -> Vec<f32> {
        (0..dim).map(|i| (seed * dim + i) as f32).collect()
    }

    fn mapped_file(rows: &[Vec<f32>], offset: usize) -> (tempfile::NamedTempFile, Arc<Mmap>) {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&vec![0u8; offset]).unwrap();
        for r in rows {
            write_f32s(&mut file, r).unwrap();
        }
        file.flush().unwrap();
        let map = Arc::new(unsafe { Mmap::map(file.as_file()).unwrap() });
        (file, map)
    }

    #[test]
    fn rows_cross_chunk_boundaries_in_order() {
        let dim = 3;
        let rows: Vec<Vec<f32>> = (0..CHUNK_ROWS * 2 + 5).map(|i| row(dim, i)).collect();
        let storage = VectorStorage::from_rows(dim, rows.clone()).unwrap();
        assert_eq!(storage.len(), rows.len());
        assert_eq!(storage.chunks.len(), 2);
        assert_eq!(storage.chunks[0].len(), CHUNK_ROWS * dim);
        assert_eq!(storage.to_rows(), rows);
        assert!(storage.row(rows.len()).is_none());
    }

    #[test]
    fn push_rejects_a_row_of_the_wrong_dimension() {
        let mut storage = VectorStorage::new(4);
        assert!(storage.push(&[1.0, 2.0]).is_err());
        assert!(VectorStorage::default().push(&[]).is_err());
        assert_eq!(storage.len(), 0);
    }

    #[test]
    fn heap_rows_reread_from_little_endian_bytes() {
        let dim = 5;
        let rows: Vec<Vec<f32>> = (0..CHUNK_ROWS + 3).map(|i| row(dim, i)).collect();
        let mut bytes = Vec::new();
        for r in &rows {
            write_f32s(&mut bytes, r).unwrap();
        }
        let storage = VectorStorage::from_le_bytes(dim, &bytes, rows.len()).unwrap();
        assert_eq!(storage.mapped_rows(), 0);
        assert_eq!(storage.to_rows(), rows);
        assert!(VectorStorage::from_le_bytes(dim, &bytes[..bytes.len() - 1], rows.len()).is_err());
    }

    #[test]
    fn snapshot_segments_hold_the_asked_rows_in_order() {
        let dim = 2;
        let rows: Vec<Vec<f32>> = (0..CHUNK_ROWS + 7).map(|i| row(dim, i)).collect();
        let storage = VectorStorage::from_rows(dim, rows.clone()).unwrap();
        let all: Vec<f32> = storage
            .snapshot(rows.len())
            .unwrap()
            .segments()
            .flatten()
            .copied()
            .collect();
        assert_eq!(all, rows.concat());
        let prefix: Vec<f32> = storage
            .snapshot(CHUNK_ROWS + 2)
            .unwrap()
            .segments()
            .flatten()
            .copied()
            .collect();
        assert_eq!(prefix, rows[..CHUNK_ROWS + 2].concat());
        assert!(storage.snapshot(rows.len() + 1).is_err());
    }

    #[test]
    fn mapped_rows_then_pushed_rows_read_back() {
        if !CAN_MAP_ROWS {
            return;
        }
        let dim = 4;
        let on_disk: Vec<Vec<f32>> = (0..10).map(|i| row(dim, i)).collect();
        let (_file, map) = mapped_file(&on_disk, 64);
        let mut storage = VectorStorage::mapped(dim, map, 64, on_disk.len()).unwrap();
        storage.push(&row(dim, 10)).unwrap();
        assert_eq!(storage.mapped_rows(), 10);
        assert!(storage.chunks.is_empty());
        assert_eq!(
            storage.tail.len(),
            dim,
            "only the pushed row is on the heap"
        );
        assert_eq!(storage.row(3).unwrap(), on_disk[3].as_slice());
        assert_eq!(storage.row(10).unwrap(), row(dim, 10).as_slice());
    }

    #[test]
    fn mapping_past_the_end_of_the_file_is_refused() {
        if !CAN_MAP_ROWS {
            return;
        }
        let (_file, map) = mapped_file(&[row(4, 0)], 0);
        assert!(VectorStorage::mapped(4, map.clone(), 0, 2).is_err());
        assert!(VectorStorage::mapped(4, map, 2, 1).is_err());
    }

    #[test]
    fn rebase_maps_saved_rows_and_keeps_rows_pushed_after() {
        if !CAN_MAP_ROWS {
            return;
        }
        let dim = 4;
        let rows: Vec<Vec<f32>> = (0..20).map(|i| row(dim, i)).collect();
        let mut storage = VectorStorage::from_rows(dim, rows[..15].to_vec()).unwrap();
        let saved = storage.snapshot(15).unwrap();
        for r in &rows[15..] {
            storage.push(r).unwrap();
        }
        let (_file, map) = mapped_file(&rows[..15], 0);
        assert!(storage.rebase(&saved, map, 0).unwrap());
        assert_eq!(storage.mapped_rows(), 15);
        assert_eq!(storage.tail.len(), 5 * dim);
        assert_eq!(storage.to_rows(), rows);
    }

    #[test]
    fn rebase_skips_storage_replaced_since_the_snapshot() {
        if !CAN_MAP_ROWS {
            return;
        }
        let dim = 4;
        let rows: Vec<Vec<f32>> = (0..3).map(|i| row(dim, i)).collect();
        let saved = VectorStorage::from_rows(dim, rows.clone())
            .unwrap()
            .snapshot(3)
            .unwrap();
        let mut replaced = VectorStorage::from_rows(dim, rows.clone()).unwrap();
        let (_file, map) = mapped_file(&rows, 0);
        assert!(!replaced.rebase(&saved, map, 0).unwrap());
        assert_eq!(replaced.mapped_rows(), 0);
        assert_eq!(replaced.to_rows(), rows);
    }
}
