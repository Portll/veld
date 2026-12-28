//! HTTP API Handlers - Modular organization of the REST API
//!
//! This module contains all HTTP handlers extracted from the monolithic main.rs.
//! Each submodule handles a specific domain of functionality.

// Core modules
pub mod lenient_json;
pub mod replica;
pub mod replication;
pub mod router;
pub mod state;
pub mod types;

// Health and utilities
pub mod health;
pub mod utils;

// Memory core operations
pub mod crud;
pub mod memory_ops;
pub mod recall;
pub mod remember;
pub mod ui;

// Advanced memory operations
pub mod compression;
pub mod facts;
pub mod lineage;
pub mod search;

// Knowledge graph
pub mod gap_analysis;
mod gap_runs;
pub mod graph;
pub mod visualization;

// Static docs hosting (mdBook output)
pub mod docs;

// Task management
pub mod todos;

// MCP and webhooks
pub mod mif;
pub mod webhooks;

// External integrations
pub mod integrations;

// Multi-format text ingestion
pub mod ingest;

// Cold-start project seeding
pub mod seed;

// Session and user management
pub mod sessions;
pub mod users;

// File and codebase memory
pub mod files;

// Background processing
pub mod consolidation;

// Embedding spaces and the maps between them
pub mod spaces;

// Moving the primary embedder at runtime
pub mod embedder_swap;

// Admin operational endpoints (rate-limit reset, etc.)
pub mod admin;

// Admin-gated backend export / import / migrate (ADR 0006 WP2)
pub mod storage_migration;

// Context blocks (Letta-style mutable agent state)
pub mod context_blocks;

// Datasets (W7 — relational-backed tabular storage)
pub mod datasets;

// Query planner HTTP surface (W6 — explainable multi-source planning)
pub mod query;

// Shared B4 temporal answer-derivation (used by /api/query/execute + /api/recall)
pub mod temporal_derivation;

// Sleep-time / observational memory orchestrator (V1)
pub mod sleep_time;

// A/B testing
pub mod ab_testing;

// External dimension push (graph topological health — Sleight integration)
pub mod external_dimensions;

// Cognitive dials — runtime tuning surface (reconsolidation + retrieval knobs)
pub mod dials;

// Prompt generation (end-to-end context assembly) and entity resolution
pub mod prompt_gen;

// User auth (Phase C) — password + TOTP + recovery codes behind a flag
pub mod user_auth;
// Administering logins and keys: Admin session plus step-up
pub mod keys;
pub mod user_admin;

// Test utilities (compiled only in test builds)
#[cfg(test)]
pub mod test_helpers;

// Re-export commonly used items
pub use router::{
    build_probe_routes, build_protected_routes, build_public_routes, build_router, AppState,
};
pub use state::MultiUserMemoryManager;
pub use types::*;
