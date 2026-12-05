use axum::{
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{env, net::SocketAddr};

#[derive(Clone)]
struct AppState {
    backend: String,
    api_key: Option<String>,
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    service: &'static str,
    backend_configured: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    #[serde(flatten)]
    rest: serde_json::Map<String, Value>,
}

async fn health(State(state): State<AppState>) -> Json<Health> {
    Json(Health {
        status: "ok",
        service: "pocketvps-gateway",
        backend_configured: !state.backend.is_empty(),
    })
}

async fn models(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, String)> {
    authorize(&state, &headers)?;
    let url = format!("{}/v1/models", state.backend);
    let response = reqwestless_error("Model listing proxy is not yet enabled; configure the inference backend adapter in the next milestone.", &url);
    Err((StatusCode::NOT_IMPLEMENTED, response))
}

fn authorize(state: &AppState, headers: &HeaderMap) -> Result<(), (StatusCode, String)> {
    if let Some(expected) = &state.api_key {
        let supplied = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        let expected_header = format!("Bearer {}", expected);
        if supplied != expected_header {
            return Err((StatusCode::UNAUTHORIZED, "Missing or invalid bearer token".into()));
        }
    }
    Ok(())
}

fn reqwestless_error(message: &str, _url: &str) -> String {
    message.to_string()
}

async fn chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<ChatRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    authorize(&state, &headers)?;
    let _model = payload.model;
    let _request = payload.rest;
    if state.backend.is_empty() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "Set POCKETVPS_BACKEND_URL to a local inference server".into()));
    }
    Err((StatusCode::NOT_IMPLEMENTED, "Inference forwarding adapter is the next implementation milestone. The gateway intentionally does not fabricate model responses.".into()))
}

#[tokio::main]
async fn main() {
    let backend = env::var("POCKETVPS_BACKEND_URL").unwrap_or_default().trim_end_matches('/').to_string();
    let api_key = env::var("POCKETVPS_API_KEY").ok().filter(|v| !v.is_empty());
    let bind = env::var("POCKETVPS_BIND").unwrap_or_else(|_| "127.0.0.1:8787".into());
    let addr: SocketAddr = bind.parse().expect("POCKETVPS_BIND must be a valid socket address");

    if !addr.ip().is_loopback() && api_key.is_none() {
        panic!("Refusing non-loopback bind without POCKETVPS_API_KEY");
    }

    let state = AppState { backend, api_key };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind failed");
    println!("PocketVPS gateway listening on http://{}", addr);
    axum::serve(listener, app).await.expect("server failed");
}
