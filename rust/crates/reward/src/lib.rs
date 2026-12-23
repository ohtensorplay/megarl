//! Lightweight reward verification for megaRL.
//!
//! Math answers are checked by symbolic normalization plus numeric evaluation
//! at deterministic sample points; generic answers use exact match; both are
//! dispatched through a bounded pool with retries. Untrusted code execution
//! and benchmark grading belong to external sandbox services (AgentENV / E2B /
//! SandboxFusion / Harbor), matching the architecture of verl and slime.

pub mod math;
pub mod pool;

pub use math::{extract_answer, math_equivalent, normalize_answer, numeric_value, verify_math};
pub use pool::{
    route_domain, verify_batch_json, verify_one, Domain, PoolStats, VerifyOutcome, VerifyPool,
    VerifyRequest,
};
