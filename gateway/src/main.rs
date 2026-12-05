use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{env, net::SocketAddr, time::Duration};

#[derive(Clone)]
struct AppState {
    backend: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    service: &'static str,
    backend_configured: bool,
}

async fn health(State(state): State<AppState>) -> Json<Health> {
    Json(Health {
        status: "ok",
        service: "pocketvps-gateway",
        backend_configured: !state.backend.is_empty(),
    })
}

async fn ready(State(state): State<AppState>) -> Result<Json<Value>, (StatusCode, String)> {
    if state.backend.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "POCKETVPS_BACKEND_URL is not configured".into(),
        ));
    }

    let response = state
        .client
        .get(format!("{}/health", state.backend))
        .send()
        .await
        .map_err(|error| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("inference backend is not reachable: {error}"),
            )
        })?;

    if !response.status().is_success() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            format!("inference backend health returned {}", response.status()),
        ));
    }

    Ok(Json(json!({
        "status": "ready",
        "service": "pocketvps-gateway",
        "backend": "reachable"
    })))
}

fn authorize(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, String)> {
    if let Some(expected) = &state.api_key {
        let supplied = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        let expected_header = format!("Bearer {expected}");
        if supplied != expected_header {
            return Err((
                StatusCode::UNAUTHORIZED,
                "Missing or invalid bearer token".into(),
            ));
        }
    }
    Ok(())
}

async fn upstream_to_response(
    upstream: reqwest::Response,
) -> Result<Response, (StatusCode, String)> {
    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let body = upstream.bytes().await.map_err(|error| {
        (
            StatusCode::BAD_GATEWAY,
            format!("failed to read inference backend response: {error}"),
        )
    })?;

    let mut builder = Response::builder().status(status);
    if let Some(value) = content_type {
        builder = builder.header(header::CONTENT_TYPE, value);
    }
    builder
        .body(Body::from(body))
        .map_err(|error| (StatusCode::BAD_GATEWAY, error.to_string()))
}

async fn models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, (StatusCode, String)> {
    authorize(&state, &headers)?;
    if state.backend.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "Set POCKETVPS_BACKEND_URL to a local inference server".into(),
        ));
    }

    let upstream = state
        .client
        .get(format!("{}/v1/models", state.backend))
        .send()
        .await
        .map_err(|error| {
            (
                StatusCode::BAD_GATEWAY,
                format!("inference backend request failed: {error}"),
            )
        })?;

    upstream_to_response(upstream).await
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, (StatusCode, String)> {
    authorize(&state, &headers)?;
    if state.backend.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "Set POCKETVPS_BACKEND_URL to a local inference server".into(),
        ));
    }

    let request: Value = serde_json::from_slice(&body).map_err(|error| {
        (
            StatusCode::BAD_REQUEST,
            format!("request body must be valid JSON: {error}"),
        )
    })?;

    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "Streaming is not implemented in this gateway version; send stream=false or omit stream".into(),
        ));
    }

    let upstream = state
        .client
        .post(format!("{}/v1/chat/completions", state.backend))
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await
        .map_err(|error| {
            (
                StatusCode::BAD_GATEWAY,
                format!("inference backend request failed: {error}"),
            )
        })?;

    upstream_to_response(upstream).await
}

#[tokio::main]
async fn main() {
    let backend = env::var("POCKETVPS_BACKEND_URL")
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    let api_key = env::var("POCKETVPS_API_KEY")
        .ok()
        .filter(|value| !value.is_empty());
    let bind =
        env::var("POCKETVPS_BIND").unwrap_or_else(|_| "127.0.0.1:8787".into());
    let addr: SocketAddr = bind
        .parse()
        .expect("POCKETVPS_BIND must be a valid socket address");

    if !addr.ip().is_loopback() && api_key.is_none() {
        panic!("Refusing non-loopback bind without POCKETVPS_API_KEY");
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(300))
        .build()
        .expect("failed to create HTTP client");

    let state = AppState {
        backend,
        api_key,
        client,
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/readyz", get(ready))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("bind failed");
    println!("PocketVPS gateway listening on http://{addr}");
    axum::serve(listener, app).await.expect("server failed");
}
