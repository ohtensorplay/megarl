//! HTTP front end for the lightweight Rust reward pool (math / exact match).
//!
//! Untrusted code execution and benchmark grading are delegated to external
//! sandbox services (AgentENV / E2B / SandboxFusion / Harbor), not embedded
//! inside megaRL.

use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use megarl_reward::verify_batch_json;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub verified: AtomicU64,
    pub errors: AtomicU64,
    pub auth_rejected: AtomicU64,
}

#[derive(Clone, Debug)]
pub struct RewardState {
    pub token: Option<String>,
    pub workers: usize,
    pub max_retries: u32,
    pub max_batch: usize,
    pub metrics: Arc<Metrics>,
}

impl Default for RewardState {
    fn default() -> Self {
        Self::new(None, 4, 1)
    }
}

impl RewardState {
    pub fn new(token: Option<String>, workers: usize, max_retries: u32) -> Self {
        assert!(workers >= 1, "workers must be positive");
        Self {
            token,
            workers,
            max_retries,
            max_batch: std::env::var("MEGARL_REWARD_MAX_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096),
            metrics: Arc::new(Metrics::default()),
        }
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        match &self.token {
            None => true,
            Some(expected) => headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .map(|v| v.strip_prefix("Bearer ").unwrap_or(v) == expected)
                .unwrap_or(false),
        }
    }
}

fn bad_request(message: impl Into<String>) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": message.into()}))).into_response()
}

pub async fn health() -> Response {
    Json(json!({"ok": true, "service": "megarl-reward"})).into_response()
}

pub async fn metrics(State(state): State<RewardState>) -> Response {
    Json(json!({
        "requests": state.metrics.requests.load(Ordering::Relaxed),
        "verified": state.metrics.verified.load(Ordering::Relaxed),
        "errors": state.metrics.errors.load(Ordering::Relaxed),
        "auth_rejected": state.metrics.auth_rejected.load(Ordering::Relaxed),
        "workers": state.workers,
        "max_retries": state.max_retries,
    }))
    .into_response()
}

/// `POST /verify` accepts either `{"requests":[...], "workers":N,
/// "max_retries":N}` or a bare array of verify requests.
pub async fn verify(
    State(state): State<RewardState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if !state.authorized(&headers) {
        state.metrics.auth_rejected.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let requests = if payload.is_array() {
        payload.clone()
    } else {
        match payload.get("requests") {
            Some(value) if value.is_array() => value.clone(),
            _ => return bad_request("requests must be an array"),
        }
    };
    let count = requests.as_array().map(Vec::len).unwrap_or(0);
    if count == 0 || count > state.max_batch {
        return bad_request(format!("batch size must be 1..={}", state.max_batch));
    }
    let workers = payload
        .get("workers")
        .and_then(Value::as_u64)
        .unwrap_or(state.workers as u64)
        .clamp(1, 64) as usize;
    let retries = payload
        .get("max_retries")
        .and_then(Value::as_u64)
        .unwrap_or(state.max_retries as u64)
        .min(10) as u32;

    let request_json = requests.to_string();
    let (outcomes, stats) = match verify_batch_json(&request_json, workers, retries) {
        Ok(result) => result,
        Err(e) => {
            state.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return bad_request(format!("invalid request: {e}"));
        }
    };
    let outcomes: Value = match serde_json::from_str(&outcomes) {
        Ok(value) => value,
        Err(e) => {
            state.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return bad_request(format!("outcome serialization failed: {e}"));
        }
    };
    let stats: Value = serde_json::from_str(&stats).unwrap_or_else(|_| json!({}));
    state.metrics.verified.fetch_add(count as u64, Ordering::Relaxed);
    Json(json!({"outcomes": outcomes, "stats": stats})).into_response()
}

pub fn router(state: RewardState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/verify", post(verify))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn body(response: Response) -> Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn verifies_a_batch_and_counts_metrics() {
        let state = RewardState::default();
        let payload = json!({"requests": [
            {"request_id": 1, "domain": "math", "response": "0.5", "expected": "1/2"},
            {"request_id": 2, "domain": "generic", "response": "yes", "expected": "yes"}
        ]});
        let response = verify(State(state.clone()), HeaderMap::new(), Json(payload)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value = body(response).await;
        assert_eq!(value["outcomes"][0]["reward"], 1.0);
        assert_eq!(value["outcomes"][1]["reward"], 1.0);
        assert_eq!(state.metrics.verified.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn rejects_missing_token_and_bad_batches() {
        let state = RewardState::new(Some("secret".into()), 2, 1);
        let payload = json!([{"request_id": 1, "domain": "generic", "response": "a", "expected": "a"}]);
        let denied = verify(State(state.clone()), HeaderMap::new(), Json(payload.clone())).await;
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(state.metrics.auth_rejected.load(Ordering::Relaxed), 1);

        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, "Bearer secret".parse().unwrap());
        let ok = verify(State(state.clone()), headers.clone(), Json(payload)).await;
        assert_eq!(ok.status(), StatusCode::OK);

        let empty = verify(State(state), headers, Json(json!([]))).await;
        assert_eq!(empty.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn health_and_metrics_are_public() {
        let state = RewardState::default();
        assert_eq!(body(health().await).await["ok"], true);
        let value = body(metrics(State(state)).await).await;
        assert_eq!(value["workers"], 4);
        assert_eq!(value["verified"], 0);
    }
}
