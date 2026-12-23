<!-- GENERATED FILE — do not edit by hand.
     Source: src/**/*.rs (register_* macro calls)
     Generator: docs/generators/src/bin/gen-metrics.rs
     Regenerate: bash docs/regenerate.sh
     (or, inside docs/generators/, run `cargo run --bin gen-metrics`) -->

# Metrics Reference

Veld exposes **82** Prometheus metrics on the `/metrics` endpoint. Visibility is configured by `VELD_METRICS_PUBLIC` — when `true`, `/metrics` is unauthenticated; otherwise it requires an API key.

| Name | Kind | Help | Source |
|---|---|---|---|
| `veld_active_users` | IntGauge | Number of users with active memory sessions | `src/metrics.rs` |
| `veld_batch_store_duration_seconds` | Histogram | Batch memory store operation duration | `src/metrics.rs` |
| `veld_batch_store_size` | Histogram | Number of memories in batch store operations | `src/metrics.rs` |
| `veld_checkpoint_persist_total` | IntCounterVec | Total projection checkpoint persist operations | `src/metrics.rs` |
| `veld_concurrent_requests` | IntGauge | Current number of concurrent requests | `src/metrics.rs` |
| `veld_consolidate_duration_seconds` | Histogram | Memory consolidation operation duration | `src/metrics.rs` |
| `veld_consolidate_total` | IntCounterVec | Total memory consolidation operations | `src/metrics.rs` |
| `veld_cross_encoder_pairs_total` | IntCounterVec | Cross-encoder pairs scored, by source (model or cache) | `src/metrics.rs` |
| `veld_cross_encoder_sessions` | IntGaugeVec | Open ONNX sessions per cross-encoder model | `src/metrics.rs` |
| `veld_dream_replay_edges_created_total` | IntCounter | Graph edges discovered during dream replay consolidation | `src/metrics.rs` |
| `veld_dream_replay_pairs_evaluated_total` | IntCounter | Memory pairs compared during dream replay | `src/metrics.rs` |
| `veld_embed_background_duration_seconds` | Histogram | Background embed_and_index operation duration | `src/metrics.rs` |
| `veld_embedding_backlog_drained_total` | IntCounter | Backlogged memories given a vector by the drainer | `src/metrics.rs` |
| `veld_embedding_backlog_pending` | IntGaugeVec | Memories stored without a vector, awaiting the embedder | `src/metrics.rs` |
| `veld_embedding_cache_content_size` | IntGauge | Current number of entries in content embedding cache | `src/metrics.rs` |
| `veld_embedding_cache_content_total` | IntCounterVec | Content embedding cache operations | `src/metrics.rs` |
| `veld_embedding_cache_query_size` | IntGauge | Current number of entries in query embedding cache | `src/metrics.rs` |
| `veld_embedding_cache_query_total` | IntCounterVec | Query embedding cache operations | `src/metrics.rs` |
| `veld_embedding_fallback_total` | IntCounter | Embedding requests served by VELD_EMBEDDING_API_FALLBACK_URL | `src/metrics.rs` |
| `veld_embedding_generate_duration_seconds` | HistogramVec | Embedding generation duration | `src/metrics.rs` |
| `veld_embedding_generate_total` | IntCounterVec | Total embedding generations | `src/metrics.rs` |
| `veld_embedding_timeout_total` | IntCounter | Total embedding generation timeouts | `src/metrics.rs` |
| `veld_errors_total` | IntCounterVec | Total errors by type | `src/metrics.rs` |
| `veld_graph_degree_cap_pruned_edges_total` | IntCounter | Graph edges deleted by the insert-time per-entity degree cap | `src/metrics.rs` |
| `veld_graph_hub_edges_skipped_total` | IntCounter | Co-occurrence edges skipped because a derived entity was already at the degree cap | `src/metrics.rs` |
| `veld_heap_bytes_total` | IntGauge | Total estimated heap usage across all users | `src/metrics.rs` |
| `veld_hebbian_reinforce_duration_seconds` | HistogramVec | Hebbian reinforcement operation duration | `src/metrics.rs` |
| `veld_hebbian_reinforce_total` | IntCounterVec | Total Hebbian reinforcement operations | `src/metrics.rs` |
| `veld_hebbian_strengthen_events_total` | IntCounterVec | Synapse strengthening events by evidential outcome | `src/metrics.rs` |
| `veld_http_request_duration_seconds` | HistogramVec | HTTP request duration in seconds | `src/metrics.rs` |
| `veld_http_requests_total` | IntCounterVec | Total HTTP requests | `src/metrics.rs` |
| `veld_intent_log_append_duration_seconds` | Histogram | Intent log append duration | `src/metrics.rs` |
| `veld_intent_log_append_total` | IntCounterVec | Total intent log append operations | `src/metrics.rs` |
| `veld_intent_log_durable_end_offset_bytes` | IntGauge | Byte offset after the last durable intent log frame | `src/metrics.rs` |
| `veld_intent_log_next_lsn` | IntGauge | LSN that will be assigned to the next intent log append | `src/metrics.rs` |
| `veld_intent_log_sync_duration_seconds` | Histogram | Intent log sync (fsync) duration | `src/metrics.rs` |
| `veld_intent_log_sync_total` | IntCounterVec | Total intent log sync (fsync) operations | `src/metrics.rs` |
| `veld_intent_log_truncate_corrupt_tail_total` | IntCounter | Total intent log corrupt-tail truncation events | `src/metrics.rs` |
| `veld_legacy_fallback_branch_total` | IntCounterVec | Total fallback deserialization branch hits | `src/metrics.rs` |
| `veld_ltr_trace_graduated_total` | IntCounter | LTR trace rows graduated from PENDING to TRAINING after a feedback join | `src/metrics.rs` |
| `veld_ltr_trace_label_join_miss_total` | IntCounter | Pending LTR trace rows evicted before a feedback label arrived (lost join) | `src/metrics.rs` |
| `veld_memories_by_tier` | IntGaugeVec | Total memories by tier | `src/metrics.rs` |
| `veld_ner_lock_timeout_total` | IntCounter | Total NER session lock timeouts (degraded entity extraction) | `src/metrics.rs` |
| `veld_ontological_density_skip_total` | IntCounter | Queries where ontological filtering was disabled due to high graph density | `src/metrics.rs` |
| `veld_ontological_fallback_total` | IntCounter | Queries where ontological intent was below confidence threshold | `src/metrics.rs` |
| `veld_ontological_intent_confidence` | Histogram | Distribution of inferred ontological intent confidence scores | `src/metrics.rs` |
| `veld_ontological_rerank_boost` | Histogram | Distribution of ontological re-rank boost values applied to memories | `src/metrics.rs` |
| `veld_permit_wait_seconds` | HistogramVec | Wait for an embedding or inference permit, by pool and outcome | `src/metrics.rs` |
| `veld_permits_in_use` | IntGaugeVec | Permits held per contention pool | `src/metrics.rs` |
| `veld_projection_apply_duration_seconds` | HistogramVec | Projection apply duration (labelled per projection) | `src/metrics.rs` |
| `veld_projection_apply_total` | IntCounterVec | Total projection apply operations | `src/metrics.rs` |
| `veld_projection_checkpoint_lsn` | IntGaugeVec | Last persisted checkpoint LSN per projection | `src/metrics.rs` |
| `veld_projection_lag_records` | IntGaugeVec | How far a projection lags the head of the intent log, in records | `src/metrics.rs` |
| `veld_projection_replay_records_total` | IntCounterVec | Total records applied to a projection during replay | `src/metrics.rs` |
| `veld_recall_date_window_candidates_total` | IntCounter | Candidates the date window leg handed to RRF fusion | `src/metrics.rs` |
| `veld_recall_date_window_queries_total` | IntCounter | Queries that named a calendar day or month-year and ran the date window candidate leg | `src/metrics.rs` |
| `veld_recall_neighbour_candidates_total` | IntCounterVec | Conversation turns neighbour expansion handed to the pre-rerank pool, by direction | `src/metrics.rs` |
| `veld_reconsolidation_total` | IntCounter | Memories reconsolidated (importance updated on retrieval) | `src/metrics.rs` |
| `veld_request_queue_size` | IntGauge | Number of queued requests | `src/metrics.rs` |
| `veld_resource_limit_rejections` | IntCounterVec | Requests rejected due to resource limits | `src/metrics.rs` |
| `veld_retrieval_variance_graph` | Histogram | Average graph signal contribution to final retrieval score | `src/metrics.rs` |
| `veld_retrieval_variance_linguistic` | Histogram | Average linguistic signal contribution to final retrieval score | `src/metrics.rs` |
| `veld_retrieval_variance_semantic` | Histogram | Average semantic signal contribution to final retrieval score | `src/metrics.rs` |
| `veld_retrieve_duration_seconds` | HistogramVec | Memory retrieve operation duration | `src/metrics.rs` |
| `veld_retrieve_results` | HistogramVec | Number of results returned per query | `src/metrics.rs` |
| `veld_retrieve_total` | IntCounterVec | Total memory retrieve operations | `src/metrics.rs` |
| `veld_rocksdb_ops_duration_seconds` | HistogramVec | RocksDB operation duration | `src/metrics.rs` |
| `veld_rocksdb_ops_total` | IntCounterVec | Total RocksDB operations | `src/metrics.rs` |
| `veld_similarity_bar_evaluated_total` | IntCounterVec | Mapped-cosine comparisons against each similarity bar | `src/metrics.rs` |
| `veld_similarity_bar_fired_total` | IntCounterVec | Mapped-cosine comparisons that crossed each similarity bar | `src/metrics.rs` |
| `veld_store_duration_seconds` | Histogram | Memory store operation duration | `src/metrics.rs` |
| `veld_store_total` | IntCounterVec | Total memory store operations | `src/metrics.rs` |
| `veld_suppressor_detections_total` | IntCounter | Total suppressor events where multi-signal competition removed or demoted a candidate | `src/metrics.rs` |
| `veld_turn_context_total` | IntCounterVec | Conversation turns contextualised at ingest, by prior-turn source | `src/metrics.rs` |
| `veld_turn_derived_total` | IntCounterVec | Episode links derived into linked memories at ingest, by field | `src/metrics.rs` |
| `veld_vector_index_size_total` | IntGauge | Total number of vectors in all indices | `src/metrics.rs` |
| `veld_vector_search_duration_seconds` | Histogram | Vector search duration | `src/metrics.rs` |
| `veld_vector_search_total` | IntCounterVec | Total vector search operations | `src/metrics.rs` |
| `veld_write_gate_absorbed_total` | IntCounter | Memories absorbed by the write gate because their text exactly repeats another | `src/metrics.rs` |
| `veld_write_gate_duplicates_total` | IntCounterVec | Memories kept and tagged as duplicates by the write gate, by kind | `src/metrics.rs` |
| `veld_write_stage_duration_seconds` | HistogramVec | Duration of each stage of the memory write path | `src/metrics.rs` |
| `veld_write_stage_timeouts_total` | IntCounterVec | Write-path stages that exceeded 30 seconds | `src/metrics.rs` |

---

*Metric kind is the suffix of the macro: `counter`, `gauge`, `histogram`, `int_counter`, `int_counter_vec`, `histogram_vec`, etc.*
