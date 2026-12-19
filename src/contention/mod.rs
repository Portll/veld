//! Keeping queries fast while ingestion embeds: the lane an embed travels in and the permit
//! pools that bound how much bulk work runs at once.

pub mod lane;
pub mod permits;
pub mod queries;
