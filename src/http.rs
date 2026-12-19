//! Minimal **std-only** OpenAI-shaped HTTP layer — band B5 `PH-501a`.
//!
//! Deliberately dependency-free (`std`, no `axum`/`tokio`): the request→response mapping is
//! a **pure function** [`route`] so it is unit-testable without any socket, and the runtime
//! loop in [`crate::serve`] is a thin `std::net::TcpListener` pump over it. Loopback-only by
//! default (dry-run posture, matching the hub LAN-first rule). Full streaming/multi-slot and
//! real-model wiring land later in B5; this slice locks the wire contract.

/// A self-contained HTTP/1.1 response (fixed `Content-Length`, `Connection: close`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: String,
}

impl Response {
    pub fn json(status: u16, body: String) -> Self {
        Self {
            status,
            reason: reason_for(status),
            content_type: "application/json",
            body,
        }
    }

    /// Serialize to the exact bytes written on the socket.
    pub fn to_http_bytes(&self) -> Vec<u8> {
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
            self.body,
        )
        .into_bytes()
    }
}

fn reason_for(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    }
}

/// `(method, path)` split from the request line; `None` if it is malformed.
pub fn parse_request_line(first_line: &str) -> Option<(&str, &str)> {
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    Some((method, path))
}

/// Body after the `\r\n\r\n` header terminator (empty when there is none).
pub fn body_of(request: &str) -> &str {
    match request.find("\r\n\r\n") {
        Some(i) => &request[i + 4..],
        None => "",
    }
}

/// `Content-Length` value from a header block (case-insensitive; `0` when absent or
/// unparsable). The serve loop uses it to read the whole request body — hyper/reqwest
/// write the head and the body as separate segments, so stopping at `\r\n\r\n` would
/// drop the body (PH-507).
pub fn content_length(head: &str) -> usize {
    for line in head.lines() {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                return val.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }
    0
}

/// A request "wants streaming" when its JSON body carries `"stream": true`.
pub fn wants_stream(body: &str) -> bool {
    let b = body.replace(' ', "");
    b.contains("\"stream\":true")
}

/// `"max_tokens": N` (or `max_completion_tokens`) from a JSON body, when present and `> 0`.
/// Lets the serve loop honour the client cap instead of a fixed default (PH-501c).
pub fn max_tokens_of(body: &str) -> Option<usize> {
    for key in ["\"max_tokens\"", "\"max_completion_tokens\""] {
        if let Some(i) = body.find(key) {
            let rest = body[i + key.len()..].trim_start();
            if let Some(rest) = rest.strip_prefix(':') {
                let digits: String = rest
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(n) = digits.parse::<usize>() {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

/// Build an OpenAI-style `text/event-stream` body from completion deltas, terminated by
/// `data: [DONE]`. Each event is a `chat.completion.chunk` with an incremental assistant
/// fragment. `PH-502` builds the whole stream then writes it (Content-Length known); true
/// incremental socket writes land later in B5.
pub fn sse_body(id: &str, model: &str, deltas: &[&str]) -> String {
    let mut out = String::new();
    for (i, d) in deltas.iter().enumerate() {
        let ev = format!(
            r#"{{"id":"{id}","object":"chat.completion.chunk","model":"{model}","index":{i},"delta":{{"role":"assistant","content":"{d}"}}}}"#
        );
        out.push_str("data: ");
        out.push_str(&ev);
        out.push_str("\n\n");
    }
    let finish = format!(
        r#"{{"id":"{id}","object":"chat.completion.chunk","model":"{model}","index":{},"delta":{{}},"finish_reason":"stop"}}"#,
        deltas.len()
    );
    out.push_str("data: ");
    out.push_str(&finish);
    out.push_str("\n\n");
    out.push_str("data: [DONE]\n\n");
    out
}

/// Route with an explicit live metrics snapshot (PH-505). `GET /metrics` renders `m`.
pub fn route_with(request: &[u8], m: &crate::hub::Metrics) -> Response {
    let text = match std::str::from_utf8(request) {
        Ok(t) => t,
        Err(_) => return Response::json(400, r#"{"error":"invalid utf-8"}"#.to_string()),
    };
    let first_line = text.lines().next().unwrap_or("");
    let (method, path) = match parse_request_line(first_line) {
        Some(mp) => mp,
        None => return Response::json(400, r#"{"error":"malformed request line"}"#.to_string()),
    };

    match (method, path) {
        ("GET", "/health") => Response::json(
            200,
            format!(
                r#"{{"ok":true,"name":"{}","version":"{}"}}"#,
                crate::CRATE_NAME,
                crate::VERSION
            ),
        ),
        ("GET", "/metrics") => Response::json(200, m.to_json()),
        ("GET", crate::serve::PATH_MODELS) => Response::json(
            200,
            r#"{"object":"list","data":[{"id":"rusty-engine","object":"model","owned_by":"platinoff"}]}"#
                .to_string(),
        ),
        ("GET", crate::serve::PATH_CHAT_COMPLETIONS) => {
            Response::json(405, r#"{"error":"method not allowed, use POST"}"#.to_string())
        }
        ("POST", crate::serve::PATH_CHAT_COMPLETIONS) => {
            let body = body_of(text);
            if wants_stream(body) {
                let sse = sse_body("cmpl-0", "rusty-engine", &[]);
                Response {
                    status: 200,
                    reason: "OK",
                    content_type: "text/event-stream",
                    body: sse,
                }
            } else {
                Response::json(
                    200,
                    r#"{"id":"cmpl-0","object":"chat.completion","model":"rusty-engine","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}"#
                        .to_string(),
                )
            }
        }
        ("GET", _) | ("POST", _) => {
            Response::json(404, format!(r#"{{"error":"no route {path}"}}"#))
        }
        (mth, _) => Response::json(405, format!(r#"{{"error":"unsupported method {mth}"}}"#)),
    }
}

/// Route a raw HTTP request against zero-valued metrics (the pure slice used in unit tests
/// that don't care about counters). Live serve calls [`route_with`].
pub fn route(request: &[u8]) -> Response {
    route_with(request, &crate::hub::Metrics::zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(line: &str) -> Vec<u8> {
        format!("{line}\r\nHost: 127.0.0.1\r\n\r\n").into_bytes()
    }

    #[test]
    fn health_reports_name_and_version() {
        let r = route(&req("GET /health HTTP/1.1"));
        assert_eq!(r.status, 200);
        assert!(r
            .body
            .contains(&format!("\"version\":\"{}\"", crate::VERSION)));
        assert!(r.body.contains("\"ok\":true"));
    }

    #[test]
    fn models_lists_the_engine() {
        let r = route(&req("GET /v1/models HTTP/1.1"));
        assert_eq!(r.status, 200);
        assert!(r.body.contains("rusty-engine"));
        assert_eq!(r.content_type, "application/json");
    }

    #[test]
    fn chat_completion_post_ok_get_not_allowed() {
        let post = route(&req("POST /v1/chat/completions HTTP/1.1"));
        assert_eq!(post.status, 200);
        assert!(post.body.contains("chat.completion"));
        assert!(post.body.contains("\"finish_reason\":\"stop\""));
        let get = route(&req("GET /v1/chat/completions HTTP/1.1"));
        assert_eq!(get.status, 405);
    }

    #[test]
    fn unknown_path_is_404_and_bad_line_400() {
        assert_eq!(route(&req("GET /nope HTTP/1.1")).status, 404);
        assert_eq!(route(b"garbage").status, 400);
    }

    #[test]
    fn unsupported_method_405() {
        assert_eq!(route(&req("DELETE /health HTTP/1.1")).status, 405);
    }

    #[test]
    fn response_serializes_with_correct_length() {
        let r = Response::json(200, "{\"ok\":true}".to_string());
        let bytes = r.to_http_bytes();
        let s = String::from_utf8(bytes).unwrap();
        assert!(s.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(s.contains("Content-Length: 11\r\n"));
        assert!(s.ends_with("{\"ok\":true}"));
    }

    #[test]
    fn parse_request_line_splits_method_and_path() {
        assert_eq!(
            parse_request_line("POST /v1/chat/completions HTTP/1.1"),
            Some(("POST", "/v1/chat/completions"))
        );
        assert!(parse_request_line("onlyone").is_none());
    }

    #[test]
    fn content_length_is_case_insensitive_and_defaults_zero() {
        assert_eq!(
            content_length("POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 42\r\n\r\n"),
            42
        );
        assert_eq!(
            content_length("GET /x HTTP/1.1\r\ncontent-length: 7\r\n\r\n"),
            7
        );
        assert_eq!(content_length("GET /x HTTP/1.1\r\nHost: h\r\n\r\n"), 0);
        assert_eq!(content_length("garbage"), 0);
    }

    #[test]
    fn metrics_endpoint_renders_snapshot() {
        let mut m = crate::hub::Metrics::zero();
        m.record(10, 2.0, 3);
        let r = route_with(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n", &m);
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "application/json");
        assert!(r.body.contains("\"generated_tokens\":10"));
        assert!(r.body.contains("\"active_experts\":3"));
        assert!(r.body.contains("\"peak_experts\":3"));
    }

    #[test]
    fn sse_body_is_event_framed_and_terminated() {
        let sse = sse_body("cmpl-1", "m", &["he", "llo"]);
        assert!(sse.starts_with("data: {"));
        assert!(sse.contains("\"delta\":{\"role\":\"assistant\",\"content\":\"he\"}"));
        assert!(sse.contains("\"content\":\"llo\""));
        assert!(sse.contains("\"finish_reason\":\"stop\""));
        assert!(sse.ends_with("data: [DONE]\n\n"), "{sse}");
        // every event line ends with a blank line separator
        assert_eq!(sse.matches("\n\n").count(), 4); // 2 delta + 1 finish + [DONE]
    }

    #[test]
    fn body_of_and_wants_stream() {
        let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n{\"stream\": true}";
        assert_eq!(body_of(raw), "{\"stream\": true}");
        assert!(wants_stream(body_of(raw)), "space-tolerant stream flag");
        assert!(wants_stream(r#"{"stream":true,"max_tokens":4}"#));
        assert!(!wants_stream(r#"{"stream":false}"#));
        assert_eq!(body_of("GET /health HTTP/1.1\r\n\r\n"), "");
    }

    #[test]
    fn max_tokens_parsed_and_zero_ignored() {
        assert_eq!(max_tokens_of(r#"{"max_tokens":16}"#), Some(16));
        assert_eq!(
            max_tokens_of(r#"{"stream":false,"max_tokens": 4}"#),
            Some(4)
        );
        assert_eq!(max_tokens_of(r#"{"max_completion_tokens":3}"#), Some(3));
        assert_eq!(max_tokens_of(r#"{"max_tokens":0}"#), None);
        assert_eq!(max_tokens_of(r#"{"messages":[]}"#), None);
        assert_eq!(max_tokens_of(""), None);
    }

    #[test]
    fn stream_flag_switches_to_event_stream() {
        let r = route(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n{\"stream\":true}");
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "text/event-stream");
        assert!(r.body.contains("chat.completion.chunk"));
        assert!(r.body.ends_with("data: [DONE]\n\n"));
        // non-streaming body still gets the JSON completion
        let j = route(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n{}");
        assert_eq!(j.content_type, "application/json");
        assert!(j.body.contains("chat.completion"));
    }
}
