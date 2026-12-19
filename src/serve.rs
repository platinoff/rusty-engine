//! OpenAI-compatible HTTP surface (PH-501, band B5). B0 pins the route constants
//! so the server, client and UI agree on paths; `PH-501a` adds a **std-only** request→
//! response layer (`crate::http::route`) and this thin `std::net` pump over it. PH-507
//! moves the bind to LAN-first (band 233): `rusty serve` defaults to `0.0.0.0`,
//! `--host` overrides. No auth by default (trusted LAN); set
//! `--api-key`/`RUSTY_API_KEY` to require `Authorization: Bearer <key>` on
//! everything except `GET /health` — startup warns loudly when a
//! non-loopback bind runs without a key. Connections are served one at a
//! time; read/write socket timeouts plus a total request-read deadline keep
//! a slow or idle client from holding the loop. Model chat streams SSE on `stream:true` (PH-507, bunke-rock
//! contract); full streaming/multi-slot wiring stays in B5.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

/// True when `host` only accepts local connections.
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost")
        || h.parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

/// Constant-time-ish equality for the API key (length leaks, content does not).
fn key_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `Authorization: Bearer <key>` check against the raw request head.
/// No configured key = open (trusted-LAN default, warned at startup);
/// `GET /health` stays open for keep-live probes either way.
pub fn authorized(head: &str, api_key: Option<&str>) -> bool {
    let Some(key) = api_key.filter(|k| !k.is_empty()) else {
        return true;
    };
    if head.starts_with("GET /health") {
        return true;
    }
    head.lines().skip(1).any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("authorization")
                && v.trim()
                    .strip_prefix("Bearer ")
                    .is_some_and(|t| key_eq(t.trim(), key))
        })
    })
}

/// API key from `RUSTY_API_KEY` (the CLI `--api-key` sets the same env var
/// before serving), read once per process.
fn api_key_from_env() -> Option<&'static str> {
    static KEY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        std::env::var("RUSTY_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
    })
    .as_deref()
}

pub const PATH_MODELS: &str = "/v1/models";
pub const PATH_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
/// Cap on bytes read per request (header + body). Prompts can be large, so this is
/// generous; the loop still streams only what `Content-Length` declares.
const MAX_REQUEST_BYTES: usize = 1024 * 1024;
/// Initial buffer; the loop grows it on demand up to [`MAX_REQUEST_BYTES`].
const READ_CHUNK: usize = 16 * 1024;
/// Generated-token cap when the request carries no usable `max_tokens`.
const DEFAULT_MAX_NEW: usize = 8;
/// Hard ceiling on `max_tokens` accepted from a client (guards a runaway request).
const MAX_NEW_CAP: usize = 512;
/// Idle gap allowed between request bytes before the connection is dropped.
/// Connections are served one at a time, so an idle client must not hold the
/// loop (SECURITY.md weakness 2; same 30 s read timeout as `llama_serve`).
const READ_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// Total budget for reading one request head + body. Bounds a slow-drip
/// client that keeps resetting the idle timeout; generous enough for a
/// 1 MiB-capped body over weak Wi-Fi.
const REQUEST_READ_DEADLINE: std::time::Duration = std::time::Duration::from_secs(120);
/// Idle gap allowed while writing the response before giving up on the peer.
/// Generation time is not counted: the response is built first, then written.
const WRITE_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Minimal standard base64 decoder (PH-1205 multimodal wire, no new dependency).
fn decode_b64(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = s.as_bytes();
    if bytes.len() % 4 != 0 || bytes.len() > 16 * 1024 * 1024 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for quad in bytes.chunks_exact(4) {
        let a = val(quad[0])? as u32;
        let b = val(quad[1])? as u32;
        let c = if quad[2] == b'=' {
            0
        } else {
            val(quad[2])? as u32
        };
        let d = if quad[3] == b'=' {
            0
        } else {
            val(quad[3])? as u32
        };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push((n >> 16) as u8);
        if quad[2] != b'=' {
            out.push((n >> 8) as u8);
        }
        if quad[3] != b'=' {
            out.push(n as u8);
        }
    }
    Some(out)
}

/// PH-1205: pull `messages[].images` base64 strings out of a chat request.
/// Bad base64 or a non-string entry is fail-closed (`Err` → HTTP 400).
/// Requests without the field keep the text-only path byte-for-byte.
pub fn extract_images_b64(body: &str) -> Result<Vec<Vec<u8>>, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("invalid request JSON: {e}"))?;
    let mut out = Vec::new();
    if let Some(messages) = value.get("messages").and_then(|v| v.as_array()) {
        for message in messages {
            if let Some(images) = message.get("images").and_then(|v| v.as_array()) {
                for image in images {
                    let encoded = image
                        .as_str()
                        .ok_or("images[] entries must be base64 strings")?;
                    let bytes = decode_b64(encoded).ok_or("images[] has invalid base64")?;
                    out.push(bytes);
                }
            }
        }
    }
    Ok(out)
}

/// Accept, serve and close exactly one connection — the unit `serve` loops over. `metrics`
/// accumulates across the process lifetime (PH-505 counters); `model` wires real generation.
/// PH-1306: any [`crate::textgen::Completes`] engine (dense or qwen35 hybrid) fits the slot.
pub fn serve_one(
    listener: &TcpListener,
    metrics: &mut crate::hub::Metrics,
    model: Option<&dyn crate::textgen::Completes>,
) -> std::io::Result<()> {
    let (mut stream, _peer) = listener.accept()?;
    handle_conn(&mut stream, metrics, model)
}

/// Read one request from `stream`, route it against `metrics` (+ optional real `model`),
/// write the response. With a model, POST /v1/chat/completions runs BPE→generate→decode
/// (PH-501b); otherwise the pure `route_with` stub answers.
pub fn handle_conn(
    stream: &mut TcpStream,
    metrics: &mut crate::hub::Metrics,
    model: Option<&dyn crate::textgen::Completes>,
) -> std::io::Result<()> {
    handle_conn_timed(
        stream,
        metrics,
        model,
        READ_IDLE_TIMEOUT,
        REQUEST_READ_DEADLINE,
        WRITE_IDLE_TIMEOUT,
    )
}

/// [`handle_conn`] with explicit socket timeouts, so tests can use
/// millisecond budgets instead of the production constants. A timed-out
/// read/write surfaces as `Err` (WouldBlock/TimedOut, platform-dependent)
/// and the caller closes the connection; no response is attempted.
fn handle_conn_timed(
    stream: &mut TcpStream,
    metrics: &mut crate::hub::Metrics,
    model: Option<&dyn crate::textgen::Completes>,
    read_idle: std::time::Duration,
    read_deadline: std::time::Duration,
    write_idle: std::time::Duration,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(read_idle))?;
    stream.set_write_timeout(Some(write_idle))?;
    let read_start = std::time::Instant::now();
    let mut buf = vec![0u8; READ_CHUNK];
    let mut filled = 0usize;
    let mut header_end: Option<usize> = None;
    // Read the head, then keep reading until the whole `Content-Length` body has
    // arrived (hyper/reqwest split head and body across segments — PH-507), or the cap.
    while filled < MAX_REQUEST_BYTES {
        if read_start.elapsed() > read_deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "request read deadline exceeded",
            ));
        }
        if filled == buf.len() {
            buf.resize((buf.len() * 2).min(MAX_REQUEST_BYTES), 0);
        }
        let n = stream.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
        if header_end.is_none() {
            if let Some(i) = buf[..filled].windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(i + 4);
            }
        }
        if let Some(he) = header_end {
            let head = String::from_utf8_lossy(&buf[..he]);
            let want = he.saturating_add(crate::http::content_length(&head));
            if filled >= want.min(MAX_REQUEST_BYTES) {
                break;
            }
        }
    }
    let text = String::from_utf8_lossy(&buf[..filled]).into_owned();
    if !authorized(&text, api_key_from_env()) {
        let resp = crate::http::Response::json(
            401,
            r#"{"error":"missing or bad API key (Authorization: Bearer <key>)"}"#.to_string(),
        );
        stream.write_all(&resp.to_http_bytes())?;
        stream.flush()?;
        return Ok(());
    }
    let head = text.lines().next().unwrap_or("");
    let is_chat = head.starts_with("POST ") && head.contains(PATH_CHAT_COMPLETIONS);
    let resp = match model {
        Some(tr) if is_chat => {
            // PH-501c: honour the client's max_tokens (clamped) instead of a fixed cap —
            // a 1-token request must not pay for 8 decode steps.
            let body = crate::http::body_of(&text);
            let max_new = crate::http::max_tokens_of(body)
                .unwrap_or(DEFAULT_MAX_NEW)
                .clamp(1, MAX_NEW_CAP);
            // PH-1205: multimodal wire — a base64 LE-f32 vision prefix
            // (K x d_model) can accompany one chat request. Text-only requests
            // keep the exact PH-501b response path.
            let vision_bytes: Vec<u8> = serde_json::from_str::<serde_json::Value>(body)
                .ok()
                .and_then(|v| {
                    v.get("vision_prefix_b64")
                        .and_then(|x| x.as_str())
                        .and_then(decode_b64)
                })
                .unwrap_or_default();
            match extract_images_b64(body) {
                Err(e) => {
                    metrics.record(0, 0.0, 0);
                    crate::http::Response::json(400, format!(r#"{{"error":"{}"}}"#, e))
                }
                Ok(images) => {
                    let r = if !images.is_empty() {
                        crate::textgen::chat_response_with_images(tr, body, max_new, &images)
                    } else if !vision_bytes.is_empty() {
                        crate::textgen::chat_response_with_vision(tr, body, max_new, &vision_bytes)
                    } else if crate::http::wants_stream(&text) {
                        crate::textgen::chat_stream_response(tr, body, max_new)
                    } else {
                        crate::textgen::chat_response(tr, body, max_new)
                    };
                    // PH-505: record the real decode stats (tokens + wall clock + MoE experts);
                    // the runner is the dense path, so `active_experts` is 0 until PH-406.
                    metrics.record(r.generated_tokens, r.decode_secs, r.active_experts);
                    r.response
                }
            }
        }
        _ => {
            let r = crate::http::route_with(&buf[..filled], metrics);
            if is_chat && r.status == 200 {
                metrics.record(0, 0.0, 0);
            }
            r
        }
    };
    stream.write_all(&resp.to_http_bytes())?;
    stream.flush()?;
    Ok(())
}

/// Bind `addr` (typically `127.0.0.1:PORT`) and serve forever (stub completions). Blocks.
pub fn serve(addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    accept_loop(&listener, None)
}

/// PH-501b: serve with a real [`crate::textgen::TextRunner`] bound — POST /v1/chat/completions
/// runs BPE→generate→decode over the loaded GGUF instead of the empty stub. PH-1306: the
/// same slot accepts a [`crate::textgen::TextRunner35`] (qwen35 hybrid / MiniCPM-V), so
/// callers can bind either engine without a serve-side branch.
pub fn serve_with_model(addr: &str, model: &dyn crate::textgen::Completes) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    accept_loop(&listener, Some(model))
}

/// Shared accept loop: keep-live stamping (PH-504) + per-connection routing (PH-505 counters,
/// PH-501b model). Fail-open per connection so a broken client never kills the loop.
fn accept_loop(
    listener: &TcpListener,
    model: Option<&dyn crate::textgen::Completes>,
) -> std::io::Result<()> {
    let live_dir = std::path::Path::new("target/live");
    let start = std::time::Instant::now();
    let metrics = crate::hub::Metrics::zero();
    let _ = crate::hub::write_heartbeat(
        live_dir,
        &crate::hub::Heartbeat::new(start.elapsed().as_secs()),
    );
    // PH-504: keep-live must re-stamp on a fixed tick regardless of traffic — the hub's
    // freshness window is 60s, so an idle provider that only wrote at startup +
    // per-connection fell out of host-readiness. A dedicated thread stamps every tick.
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(
            crate::hub::HEARTBEAT_TICK_SECS,
        ));
        let _ = crate::hub::write_heartbeat(
            live_dir,
            &crate::hub::Heartbeat::new(start.elapsed().as_secs()),
        );
    });
    for stream in listener.incoming() {
        let Ok(mut st) = stream else {
            continue;
        };
        // One connection at a time by design (single-model inference, like
        // `llama_serve`): `thread::scope` joins before the next accept, so a
        // slow prefill does block the loop. What must not block it forever is
        // a slow/idle *client* — `handle_conn` arms read/write socket
        // timeouts plus a total request-read deadline for that.
        let mut metrics = metrics;
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let _ = handle_conn(&mut st, &mut metrics, model);
            });
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::EngineError;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    #[test]
    fn serve_one_answers_health_over_the_wire() {
        // Bind an ephemeral loopback port, serve exactly one connection on a thread.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let mut m = crate::hub::Metrics::zero();
            serve_one(&listener, &mut m, None).expect("serve_one");
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .expect("write");
        client.flush().expect("flush");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp.contains("\"ok\":true"));
        th.join().expect("server thread");
    }

    #[test]
    fn serve_one_streams_sse_when_requested() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let mut m = crate::hub::Metrics::zero();
            serve_one(&listener, &mut m, None).expect("serve_one");
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{\"stream\":true}",
            )
            .expect("write");
        client.flush().expect("flush");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        assert!(resp.contains("Content-Type: text/event-stream\r\n"));
        assert!(resp.contains("chat.completion.chunk"));
        assert!(resp.ends_with("data: [DONE]\n\n"), "{resp}");
        th.join().expect("server thread");
    }

    #[test]
    fn api_key_gate() {
        assert!(authorized(
            "POST /v1/chat/completions HTTP/1.1\r\n\r\n",
            None
        ));
        assert!(authorized("GET /health HTTP/1.1\r\n\r\n", Some("s3cret")));
        let head = "POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\n";
        assert!(authorized(head, Some("s3cret")));
        assert!(!authorized(head, Some("wrong")));
        assert!(!authorized(
            "GET /v1/models HTTP/1.1\r\n\r\n",
            Some("s3cret")
        ));
        assert!(is_loopback_host("127.0.0.1") && !is_loopback_host("0.0.0.0"));
    }

    #[test]
    fn routes_are_openai_shaped() {
        assert_eq!(PATH_MODELS, "/v1/models");
        assert_eq!(PATH_CHAT_COMPLETIONS, "/v1/chat/completions");
    }

    /// PH-1306: any `Completes` engine fills the serve slot — a stub engine satisfies the
    /// trait object and the wire stays OpenAI-shaped, same as the dense runner.
    struct StubEngine {
        reply: &'static str,
    }

    impl crate::textgen::Completes for StubEngine {
        fn complete(&self, _messages_json: &str, _max_new: usize) -> Result<String, EngineError> {
            Ok(self.reply.to_string())
        }
        fn token_len(&self, text: &str) -> usize {
            text.split_whitespace().count()
        }
    }

    #[test]
    fn serve_one_dispatches_a_custom_completes_engine_over_the_wire() {
        let engine = StubEngine { reply: "hybrid ok" };
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let mut m = crate::hub::Metrics::zero();
            serve_one(&listener, &mut m, Some(&engine)).expect("serve_one");
        });
        let body = br#"{"model":"rusty-hybrid-1b","messages":[{"role":"user","content":"hi"}]}"#;
        let head = format!(
            "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n",
            PATH_CHAT_COMPLETIONS,
            body.len()
        );
        let mut client = TcpStream::connect(addr).expect("connect");
        client.write_all(head.as_bytes()).expect("write head");
        client.write_all(body).expect("write body");
        client.flush().expect("flush");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        th.join().expect("server thread");
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
        assert!(resp.contains("application/json"), "{resp}");
        assert!(resp.contains("hybrid ok"), "{resp}");
        // The usage block works through the trait's token_len, not a hardwired BPE.
        assert!(resp.contains("completion_tokens"), "{resp}");
    }

    #[test]
    fn reads_the_body_when_head_and_body_arrive_separately() {
        // hyper/reqwest write the head, then the body — a reader that stops at the
        // `\r\n\r\n` terminator would see an empty body (the PH-507 hub `null` bug).
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let mut m = crate::hub::Metrics::zero();
            serve_one(&listener, &mut m, None).expect("serve_one");
        });
        let body = b"{\"model\":\"rusty-05\",\"stream\":true}";
        let head = format!(
            "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            PATH_CHAT_COMPLETIONS,
            body.len()
        );
        let mut client = TcpStream::connect(addr).expect("connect");
        client.write_all(head.as_bytes()).expect("write head");
        client.flush().expect("flush head");
        std::thread::sleep(std::time::Duration::from_millis(50));
        client.write_all(body).expect("write body");
        client.flush().expect("flush body");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
        // `stream:true` is in the body only — SSE proves the body was fully read.
        assert!(
            resp.contains("Content-Type: text/event-stream\r\n"),
            "{resp}"
        );
        th.join().expect("server thread");
    }

    /// SECURITY.md weakness 2: an idle client (partial head, then silence)
    /// must be dropped by the read idle timeout, not hold the serve loop.
    #[test]
    fn idle_client_is_dropped_by_read_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let (mut stream, _peer) = listener.accept().expect("accept");
            let mut m = crate::hub::Metrics::zero();
            let start = std::time::Instant::now();
            let r = handle_conn_timed(
                &mut stream,
                &mut m,
                None,
                std::time::Duration::from_millis(150),
                std::time::Duration::from_secs(30),
                std::time::Duration::from_secs(30),
            );
            (r.is_err(), start.elapsed())
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1")
            .expect("write partial head");
        client.flush().expect("flush");
        // Keep the socket open and silent; the server must give up on its own.
        let (is_err, elapsed) = th.join().expect("server thread");
        assert!(is_err, "idle connection must error out");
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "idle drop took {elapsed:?}"
        );
        drop(client);
    }

    /// A slow-drip client keeps resetting the idle timeout, so the total
    /// request-read deadline is what bounds it.
    #[test]
    fn slow_drip_client_is_dropped_by_read_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let th = std::thread::spawn(move || {
            let (mut stream, _peer) = listener.accept().expect("accept");
            let mut m = crate::hub::Metrics::zero();
            let start = std::time::Instant::now();
            let r = handle_conn_timed(
                &mut stream,
                &mut m,
                None,
                std::time::Duration::from_secs(30),
                std::time::Duration::from_millis(300),
                std::time::Duration::from_secs(30),
            );
            (r.is_err(), start.elapsed())
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        // Drip one byte every 50 ms: never idle, never a complete head.
        for _ in 0..40 {
            if client.write_all(b"G").is_err() {
                break;
            }
            let _ = client.flush();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let (is_err, elapsed) = th.join().expect("server thread");
        assert!(is_err, "slow-drip connection must error out");
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "deadline drop took {elapsed:?}"
        );
        drop(client);
    }

    #[test]
    fn vision_prefix_b64_decodes_raw_f32_bytes() {
        let bytes: Vec<u8> = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let encoded = "AACAPwAAAEA="; // base64 of 1.0f32 + 2.0f32 LE
        assert_eq!(super::decode_b64(encoded), Some(bytes));
        assert_eq!(super::decode_b64("bad!"), None);
        assert_eq!(super::decode_b64("YWJjZA=="), Some(b"abcd".to_vec()));
    }
}
