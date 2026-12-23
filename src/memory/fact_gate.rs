//! The consolidation quality gate: a candidate fact passes when its embedding stays near the
//! centroid of its first few source memories, so a cluster that merged unrelated claims is
//! dropped before it is stored.
//!
//! Every heavy cycle re-derives every fact from the full corpus, and the HTTP embedder encodes
//! one text per round trip, so the gate re-encoded the same fact texts and source memories each
//! cycle: on NV-Embed that was the whole cycle (2026-12-17, fleet-perf-20261211 task 5.5).
//! [`TextVectors`] keeps each text's vector in the fact store, keyed by embedder and text hash.
//! `Embedder::encode_batch` promises element `i` equals `encode(texts[i])` whatever else shares
//! the call, so a stored vector is the one a fresh call would return.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use sha2::{Digest, Sha256};

use crate::embeddings::space::SpaceId;
use crate::embeddings::Embedder;
use crate::memory::compression::SemanticFact;
use crate::memory::types::{Memory, MemoryId};
use crate::storage::KeyValueStore;

/// Key prefix of stored text vectors: `facts_text_vector:{embedder id}:{sha256 hex}`.
pub const TEXT_VECTOR_PREFIX: &str = "facts_text_vector:";

/// Failed encodes in a row after which a pass stops asking the embedder. A request to one that is
/// down can hold its whole timeout (30 s by default), and a cold pass has over a thousand texts;
/// a server reloading an idle model answers again within this many.
const MAX_FAILURES_IN_A_ROW: u32 = 3;

/// Text vectors read through the fact store, encoded on a miss.
pub struct TextVectors<'a> {
    store: &'a dyn KeyValueStore,
    embedder: &'a dyn Embedder,
    prefix: String,
    used: HashSet<Vec<u8>>,
    failed: bool,
    failures_in_a_row: u32,
    pub stored: usize,
    pub encoded: usize,
}

impl<'a> TextVectors<'a> {
    pub fn new(store: &'a dyn KeyValueStore, embedder: &'a dyn Embedder) -> Self {
        Self {
            store,
            embedder,
            prefix: format!("{TEXT_VECTOR_PREFIX}{}:", embedder.id()),
            used: HashSet::new(),
            failed: false,
            failures_in_a_row: 0,
            stored: 0,
            encoded: 0,
        }
    }

    fn key(&self, text: &str) -> Vec<u8> {
        let digest = Sha256::digest(text.as_bytes());
        let mut key = self.prefix.clone().into_bytes();
        key.extend(hex::encode(digest).into_bytes());
        key
    }

    /// The document-side vector of `text`, `None` when it is not stored and the embedder fails
    /// or has been given up on for this pass.
    pub fn get(&mut self, text: &str) -> Option<Vec<f32>> {
        let key = self.key(text);
        self.used.insert(key.clone());
        if let Ok(Some(bytes)) = self.store.get_bytes(&key) {
            let config = bincode::config::standard();
            if let Ok((v, _)) = bincode::serde::decode_from_slice::<Vec<f32>, _>(&bytes, config) {
                self.stored += 1;
                return Some(v);
            }
        }
        if self.failures_in_a_row >= MAX_FAILURES_IN_A_ROW {
            return None;
        }
        self.encoded += 1;
        match self.embedder.encode_batch(&[text]) {
            Ok(mut vs) if vs.len() == 1 => {
                self.failures_in_a_row = 0;
                let v = vs.pop()?;
                if let Ok(bytes) = bincode::serde::encode_to_vec(&v, bincode::config::standard()) {
                    if let Err(e) = self.store.put_bytes(&key, &bytes) {
                        tracing::debug!(error = %e, "text vector not stored");
                    }
                }
                Some(v)
            }
            _ => {
                self.failed = true;
                self.failures_in_a_row += 1;
                None
            }
        }
    }

    /// The space a vector from this embedder is in.
    pub fn space_of(&self, vector: &[f32]) -> SpaceId {
        SpaceId::for_vector(self.embedder, vector)
    }

    /// Each text's vector, `None` for those [`Self::get`] could not give, so one failed request
    /// leaves only its own fact ungated.
    pub fn get_all(&mut self, texts: &[&str]) -> Vec<Option<Vec<f32>>> {
        texts.iter().map(|t| self.get(t)).collect()
    }

    /// Deletes stored vectors this pass did not read, so the store holds one cycle's working
    /// set. Skipped after a failed encode, when the pass never reached part of that set.
    pub fn sweep(&self) -> Result<usize> {
        if self.failed {
            return Ok(0);
        }
        let stale: Vec<Vec<u8>> = self
            .store
            .scan_prefix(TEXT_VECTOR_PREFIX.as_bytes(), None)?
            .into_iter()
            .map(|(key, _)| key)
            .filter(|key| !self.used.contains(key))
            .collect();
        self.store.delete_many(&stale)?;
        Ok(stale.len())
    }
}

/// What one gate pass did, for the maintenance log.
#[derive(Debug, Default, Clone, Copy)]
pub struct GateStats {
    pub facts: usize,
    pub rejected: usize,
}

/// Facts paired with their own embedding (`None` when it could not be computed), minus the
/// facts the gate rejected, in input order.
pub fn quality_gate(
    vectors: &mut TextVectors<'_>,
    facts: Vec<SemanticFact>,
    fact_embeddings: Vec<Option<Vec<f32>>>,
    memories: &[Memory],
    threshold: f32,
    max_sources: usize,
) -> (Vec<(SemanticFact, Option<Vec<f32>>)>, GateStats) {
    let by_id: HashMap<&MemoryId, &Memory> = memories.iter().map(|m| (&m.id, m)).collect();
    // None records a failed encode: a fact with a failed source passes.
    let mut encoded: HashMap<MemoryId, Option<Vec<f32>>> = HashMap::new();
    let mut stats = GateStats {
        facts: facts.len(),
        ..GateStats::default()
    };

    let gated = facts
        .into_iter()
        .zip(fact_embeddings)
        .filter(|(fact, fact_emb)| {
            let Some(ref fv) = fact_emb else { return true };
            let sources: Vec<&Memory> = fact
                .source_memories
                .iter()
                .filter_map(|id| by_id.get(id).copied())
                .take(max_sources)
                .collect();
            if sources.is_empty() {
                return true;
            }
            for m in &sources {
                let vector = encoded
                    .entry(m.id.clone())
                    .or_insert_with(|| vectors.get(&m.experience.content));
                if vector.is_none() {
                    return true;
                }
            }
            let mut source_vectors: Vec<&Vec<f32>> = Vec::with_capacity(sources.len());
            for m in &sources {
                match encoded.get(&m.id) {
                    Some(Some(v)) => source_vectors.push(v),
                    _ => return true,
                }
            }
            let sim = crate::similarity::cosine_similarity(fv, &centroid(&source_vectors));
            if sim < threshold {
                tracing::debug!(
                    fact = %fact.fact,
                    similarity = %format!("{sim:.3}"),
                    threshold,
                    "Quality gate: rejected fact diverging from source centroid"
                );
                stats.rejected += 1;
                return false;
            }
            true
        })
        .collect();
    (gated, stats)
}

/// Element-wise mean, summed in source order so the float result matches the per-fact code.
fn centroid(vectors: &[&Vec<f32>]) -> Vec<f32> {
    let dim = vectors[0].len();
    let mut c = vec![0.0f32; dim];
    for emb in vectors {
        for (i, &v) in emb.iter().enumerate() {
            if i < dim {
                c[i] += v;
            }
        }
    }
    let n = vectors.len() as f32;
    for v in &mut c {
        *v /= n;
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::compression::FactType;
    use crate::memory::types::Experience;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// Maps a text to a fixed direction and records every text it encodes; "fail…" errors.
    struct Counting(Mutex<Vec<String>>, &'static str);

    impl Counting {
        fn new() -> Self {
            Self::named("counting")
        }
        fn named(id: &'static str) -> Self {
            Self(Mutex::new(Vec::new()), id)
        }
        fn seen(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    impl Embedder for Counting {
        fn encode(&self, text: &str) -> anyhow::Result<Vec<f32>> {
            self.0.lock().unwrap().push(text.to_string());
            match text {
                t if t.starts_with("fail") => anyhow::bail!("embedder down"),
                t if t.starts_with('x') => Ok(vec![1.0, 0.0]),
                _ => Ok(vec![0.0, 1.0]),
            }
        }
        fn dimension(&self) -> usize {
            2
        }
        fn id(&self) -> &str {
            self.1
        }
    }

    #[derive(Default)]
    struct MemKv(Mutex<BTreeMap<Vec<u8>, Vec<u8>>>);

    impl KeyValueStore for MemKv {
        fn backend(&self) -> crate::config::StorageBackend {
            crate::config::StorageBackend::Redb
        }
        fn get_bytes(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn put_bytes(&self, key: &[u8], value: &[u8]) -> Result<()> {
            self.0.lock().unwrap().insert(key.to_vec(), value.to_vec());
            Ok(())
        }
        fn delete_bytes(&self, key: &[u8]) -> Result<()> {
            self.0.lock().unwrap().remove(key);
            Ok(())
        }
        fn scan_prefix(&self, prefix: &[u8], _: Option<usize>) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
            let map = self.0.lock().unwrap();
            Ok(map
                .iter()
                .filter(|(k, _)| k.starts_with(prefix))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect())
        }
        fn flush(&self) -> Result<()> {
            Ok(())
        }
        fn put_many(&self, pairs: &[(Vec<u8>, Vec<u8>)]) -> Result<()> {
            for (k, v) in pairs {
                self.put_bytes(k, v)?;
            }
            Ok(())
        }
        fn delete_many(&self, keys: &[Vec<u8>]) -> Result<()> {
            for k in keys {
                self.delete_bytes(k)?;
            }
            Ok(())
        }
    }

    fn memory(content: &str) -> Memory {
        let experience = Experience {
            content: content.to_string(),
            ..Default::default()
        };
        let id = MemoryId(uuid::Uuid::new_v4());
        Memory::new(id, experience, 0.5, None, None, None, None)
    }

    fn fact(text: &str, sources: &[&Memory]) -> SemanticFact {
        let now = chrono::Utc::now();
        SemanticFact {
            id: uuid::Uuid::new_v4().to_string(),
            fact: text.to_string(),
            confidence: 0.8,
            support_count: 1,
            source_memories: sources.iter().map(|m| m.id.clone()).collect(),
            related_entities: Vec::new(),
            created_at: now,
            last_reinforced: now,
            fact_type: FactType::Preference,
            valid_from: Some(now),
            valid_until: None,
            superseded_by: None,
            supersedes: Vec::new(),
            purged_at: None,
            purge_reason: None,
        }
    }

    fn gate(
        kv: &MemKv,
        embedder: &Counting,
        facts: Vec<SemanticFact>,
        embs: Vec<Option<Vec<f32>>>,
        memories: &[Memory],
        max_sources: usize,
    ) -> Vec<String> {
        let mut vectors = TextVectors::new(kv, embedder);
        let (kept, _) = quality_gate(&mut vectors, facts, embs, memories, 0.6, max_sources);
        kept.into_iter().map(|(f, _)| f.fact).collect()
    }

    #[test]
    fn a_source_is_encoded_once_per_pass_and_never_again_once_stored() {
        let (a, b) = (memory("x-a"), memory("x-b"));
        let memories = [a.clone(), b.clone()];
        let kv = MemKv::default();
        let first = Counting::new();
        let facts = || vec![fact("f1", &[&a, &b]), fact("f2", &[&b, &a])];
        let embs = || vec![Some(vec![1.0, 0.0]), Some(vec![1.0, 0.0])];

        let kept = gate(&kv, &first, facts(), embs(), &memories, 5);
        assert_eq!(kept, vec!["f1", "f2"]);
        assert_eq!(first.seen(), vec!["x-a", "x-b"]);

        let second = Counting::new();
        let kept = gate(&kv, &second, facts(), embs(), &memories, 5);
        assert_eq!(kept, vec!["f1", "f2"]);
        assert!(second.seen().is_empty());
    }

    #[test]
    fn a_fact_far_from_its_sources_is_rejected_and_a_failed_source_passes() {
        let (near, far, broken) = (memory("x-near"), memory("y-far"), memory("fail"));
        let facts = vec![
            fact("kept", &[&near]),
            fact("dropped", &[&far]),
            fact("unjudged", &[&near, &broken]),
            fact("no embedding", &[&far]),
        ];
        let v = || Some(vec![1.0, 0.0]);
        let embs = vec![v(), v(), v(), None];

        let kept = gate(
            &MemKv::default(),
            &Counting::new(),
            facts,
            embs,
            &[near, far, broken],
            5,
        );

        assert_eq!(kept, vec!["kept", "unjudged", "no embedding"]);
    }

    #[test]
    fn only_the_first_max_sources_present_in_the_corpus_are_read() {
        let ms: Vec<Memory> = (0..4).map(|i| memory(&format!("x-{i}"))).collect();
        let missing = memory("x-missing");
        let refs: Vec<&Memory> = std::iter::once(&missing).chain(ms.iter()).collect();
        let embedder = Counting::new();

        gate(
            &MemKv::default(),
            &embedder,
            vec![fact("f", &refs)],
            vec![Some(vec![1.0, 0.0])],
            &ms,
            2,
        );

        assert_eq!(embedder.seen(), vec!["x-0", "x-1"]);
    }

    #[test]
    fn a_failed_text_leaves_the_others_their_vectors() {
        let kv = MemKv::default();
        let embedder = Counting::new();
        let mut vectors = TextVectors::new(&kv, &embedder);

        let v = Some(vec![1.0, 0.0]);
        assert_eq!(
            vectors.get_all(&["x-1", "fail", "x-2"]),
            vec![v.clone(), None, v]
        );
    }

    #[test]
    fn an_embedder_that_stays_down_is_given_up_on_and_stored_vectors_still_serve() {
        let kv = MemKv::default();
        TextVectors::new(&kv, &Counting::new()).get("x-stored");

        let down = Counting::new();
        let mut vectors = TextVectors::new(&kv, &down);
        vectors.get_all(&["fail-1", "fail-2", "x-up", "fail-3", "fail-4", "fail-5"]);
        assert_eq!(vectors.get("x-new"), None);
        assert_eq!(vectors.get("x-stored"), Some(vec![1.0, 0.0]));
        assert_eq!(
            down.seen(),
            vec!["fail-1", "fail-2", "x-up", "fail-3", "fail-4", "fail-5"],
            "a success resets the count and the third failure in a row ends it"
        );
        assert_eq!(vectors.sweep().unwrap(), 0);
    }

    #[test]
    fn after_an_embedder_swap_no_vector_of_the_old_one_is_read_and_the_sweep_drops_them() {
        let kv = MemKv::default();
        TextVectors::new(&kv, &Counting::named("http://h:1#old")).get("x-a");

        let new = Counting::named("http://h:1#new");
        let mut vectors = TextVectors::new(&kv, &new);
        vectors.get("x-a");
        assert_eq!(new.seen(), vec!["x-a"]);
        assert_eq!(vectors.sweep().unwrap(), 1);
        assert_eq!(kv.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn sweep_keeps_the_texts_this_pass_read_and_skips_after_a_failure() {
        let kv = MemKv::default();
        let embedder = Counting::new();
        TextVectors::new(&kv, &embedder).get_all(&["x-old", "x-kept"]);

        let mut pass = TextVectors::new(&kv, &embedder);
        pass.get("x-kept");
        assert_eq!(pass.sweep().unwrap(), 1);
        assert_eq!(kv.0.lock().unwrap().len(), 1);

        let mut failed = TextVectors::new(&kv, &embedder);
        failed.get("fail");
        assert_eq!(failed.sweep().unwrap(), 0);
        assert_eq!(kv.0.lock().unwrap().len(), 1);
    }
}
