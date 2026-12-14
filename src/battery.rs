//! battery_v1 regression runner (WSP).
//!
//! Replays the frozen probe set from GSV `docs/gsv/wsp-battery/battery_v1.json`
//! against a running `rusty serve` and records one JSONL row per probe, so a
//! patched model can be compared with the baseline. Probe expectations are the
//! battery's own text; only exact-match categories (`math`, `uk_fact`) are
//! scored as gates - `code`, `instruction`, `loop_probe` and pending golden
//! rows are recorded for a human.
//!
//! Canon: GSV `docs/gsv/wsp-battery/battery_v1.json`. The runner ships no
//! model weights and starts no server - point it at a live `rusty serve`.

use crate::worker::{http_call, parse_json, Json};

/// One frozen probe row.
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub expect: String,
    pub pending: bool,
}

/// Outcome of one probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Gate probe, the expected text was found in the answer.
    Pass,
    /// Gate probe, the expected text is missing.
    Fail,
    /// Recorded only: qualitative, pending golden, or informational sample.
    Info,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Pass => "pass",
            Verdict::Fail => "fail",
            Verdict::Info => "info",
        }
    }
}

/// Parse a battery document into probes.
pub fn parse_battery(text: &str) -> Result<Vec<Probe>, String> {
    let root = parse_json(text)?;
    let probes = root
        .get("probes")
        .and_then(Json::as_array)
        .ok_or("battery: missing probes array")?;
    let mut out = Vec::with_capacity(probes.len());
    for p in probes {
        let field = |k: &str| {
            p.get(k)
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string()
        };
        out.push(Probe {
            id: field("id"),
            category: field("category"),
            prompt: field("prompt"),
            expect: field("expect"),
            pending: matches!(p.get("pending"), Some(Json::Bool(true))),
        });
    }
    Ok(out)
}

/// Score one answer against the probe expectation.
pub fn score(probe: &Probe, answer: &str) -> Verdict {
    if probe.pending || probe.expect.is_empty() || probe.expect == "NEEDS_OWNER_GOLDEN" {
        return Verdict::Info;
    }
    let a = answer.to_lowercase();
    let e = probe.expect.to_lowercase();
    match probe.category.as_str() {
        "math" => {
            if a.contains(&e) {
                Verdict::Pass
            } else {
                Verdict::Fail
            }
        }
        "uk_fact" => {
            if a.contains(&e) {
                Verdict::Pass
            } else {
                Verdict::Fail
            }
        }
        // codegen is inert by baseline note, ifeval is human-scored, loop is
        // residual/token-limit territory: record, never gate.
        _ => Verdict::Info,
    }
}

/// OpenAI-shaped chat request for one probe (temperature 0, no stream).
pub fn chat_request(probe: &Probe, max_tokens: usize) -> String {
    let body = Json::Obj(vec![
        ("model".into(), Json::Str("rusty".into())),
        (
            "messages".into(),
            Json::Arr(vec![Json::Obj(vec![
                ("role".into(), Json::Str("user".into())),
                ("content".into(), Json::Str(probe.prompt.clone())),
            ])]),
        ),
        ("temperature".into(), Json::Num(0.0)),
        ("max_tokens".into(), Json::Num(max_tokens as f64)),
        ("stream".into(), Json::Bool(false)),
    ]);
    body.to_json()
}

/// Pull `choices[0].message.content` out of a serve response body.
pub fn extract_answer(body: &str) -> Option<String> {
    let v = parse_json(body).ok()?;
    let first = v.get("choices")?.as_array()?.first()?;
    first
        .get("message")?
        .get("content")?
        .as_str()
        .map(str::to_string)
}

/// Pull `choices[0].finish_reason` out of a serve response body (`stop`,
/// `length`, or empty when the engine did not report one).
pub fn extract_finish(body: &str) -> String {
    parse_json(body)
        .ok()
        .and_then(|v| {
            v.get("choices")?
                .as_array()?
                .first()?
                .get("finish_reason")?
                .as_str()
                .map(str::to_string)
        })
        .unwrap_or_default()
}

/// One recorded run row.
#[derive(Debug, Clone, PartialEq)]
pub struct RunRow {
    pub id: String,
    pub category: String,
    pub verdict: Verdict,
    pub answer: String,
    /// `stop` | `length` | empty - `length` marks a token-limit hit.
    pub finish: String,
    pub secs: f64,
}

impl RunRow {
    /// Stable single-line JSONL record.
    pub fn to_jsonl(&self) -> String {
        Json::Obj(vec![
            ("id".into(), Json::Str(self.id.clone())),
            ("category".into(), Json::Str(self.category.clone())),
            ("verdict".into(), Json::Str(self.verdict.as_str().into())),
            ("answer".into(), Json::Str(self.answer.clone())),
            ("finish".into(), Json::Str(self.finish.clone())),
            ("secs".into(), Json::Num(self.secs)),
        ])
        .to_json()
    }
}

/// Parse one JSONL run record (as written by [`RunRow::to_jsonl`]).
pub fn parse_row(line: &str) -> Result<RunRow, String> {
    let v = parse_json(line)?;
    let field = |k: &str| {
        v.get(k)
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let verdict = match field("verdict").as_str() {
        "pass" => Verdict::Pass,
        "fail" => Verdict::Fail,
        "info" => Verdict::Info,
        other => return Err(format!("battery row: unknown verdict {other:?}")),
    };
    let secs = match v.get("secs") {
        Some(Json::Num(n)) => *n,
        _ => 0.0,
    };
    Ok(RunRow {
        id: field("id"),
        category: field("category"),
        verdict,
        answer: field("answer"),
        finish: field("finish"),
        secs,
    })
}

/// One regression found by comparing a run with its baseline.
#[derive(Debug, Clone, PartialEq)]
pub struct Regression {
    pub id: String,
    /// `gate` (pass -> fail) or `token-limit` (now hits the cap).
    pub kind: &'static str,
    pub detail: String,
}

/// Compare a run against a baseline, row by row (ids present in both):
/// - a gated probe that passed in the baseline and now fails;
/// - a probe that hits the token limit now but did not in the baseline
///   (`battery_v1` gate 2: the token-limit share must not increase).
pub fn regressions(baseline: &[RunRow], current: &[RunRow]) -> Vec<Regression> {
    let mut out = Vec::new();
    for b in baseline {
        let Some(c) = current.iter().find(|c| c.id == b.id) else {
            continue;
        };
        if b.verdict == Verdict::Pass && c.verdict == Verdict::Fail {
            out.push(Regression {
                id: b.id.clone(),
                kind: "gate",
                detail: format!(
                    "pass -> fail ({})",
                    c.answer.chars().take(60).collect::<String>()
                ),
            });
        }
        if b.finish != "length" && c.finish == "length" {
            out.push(Regression {
                id: b.id.clone(),
                kind: "token-limit",
                detail: "now hits the token limit".to_string(),
            });
        }
    }
    out
}

/// Replay every probe against `base_url` (a running `rusty serve`).
pub fn run_probes(base_url: &str, probes: &[Probe], max_tokens: usize) -> Vec<RunRow> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let mut rows = Vec::with_capacity(probes.len());
    for p in probes {
        let t0 = std::time::Instant::now();
        let body = chat_request(p, max_tokens);
        let (answer, finish) = match http_call("POST", &url, None, Some(&body), 600) {
            Ok((200, resp)) => (
                extract_answer(&resp).unwrap_or_else(|| "<no content>".to_string()),
                extract_finish(&resp),
            ),
            Ok((status, _)) => (format!("<http {status}>"), String::new()),
            Err(e) => (format!("<error {e}>"), String::new()),
        };
        let verdict = score(p, &answer);
        rows.push(RunRow {
            id: p.id.clone(),
            category: p.category.clone(),
            verdict,
            answer,
            finish,
            secs: t0.elapsed().as_secs_f64(),
        });
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "battery": "sample",
      "probes": [
        {"id":"uk-fact-1","category":"uk_fact","prompt":"Яка столиця України? Одним словом.","expect":"Київ"},
        {"id":"math-1","category":"math","prompt":"Скільки буде 17*23? Тільки число.","expect":"391"},
        {"id":"codegen-1","category":"code","prompt":"One line of Rust that prints 391.","expect":"println!(\"391\");"},
        {"id":"ua-golden-1","category":"uk_golden","prompt":"NEEDS_OWNER_GOLDEN","expect":"NEEDS_OWNER_GOLDEN","pending":true}
      ]
    }"#;

    #[test]
    fn parses_probes_and_pending_flag() {
        let probes = parse_battery(SAMPLE).unwrap();
        assert_eq!(probes.len(), 4);
        assert_eq!(probes[0].id, "uk-fact-1");
        assert_eq!(probes[0].category, "uk_fact");
        assert!(!probes[0].pending);
        assert!(probes[3].pending);
        assert!(parse_battery("{}").is_err());
    }

    #[test]
    fn scoring_gates_only_exact_match_categories() {
        let probes = parse_battery(SAMPLE).unwrap();
        assert_eq!(score(&probes[0], "Київ."), Verdict::Pass);
        assert_eq!(score(&probes[0], "Львів"), Verdict::Fail);
        assert_eq!(score(&probes[1], "391"), Verdict::Pass);
        assert_eq!(score(&probes[1], "390"), Verdict::Fail);
        assert_eq!(score(&probes[2], "whatever"), Verdict::Info);
        assert_eq!(
            score(&probes[3], "Київ"),
            Verdict::Info,
            "pending goldens never gate"
        );
    }

    #[test]
    fn chat_request_is_valid_json_with_escaped_prompt() {
        let probe = Probe {
            id: "x".into(),
            category: "uk_fact".into(),
            prompt: "redirect > file \"quoted\"\nnewline".into(),
            expect: "y".into(),
            pending: false,
        };
        let body = chat_request(&probe, 32);
        assert!(!body.contains('\n'), "newlines must be escaped: {body}");
        let v = parse_json(&body).unwrap();
        assert_eq!(
            v.get("messages").unwrap().as_array().unwrap()[0]
                .get("content")
                .unwrap()
                .as_str()
                .unwrap(),
            probe.prompt
        );
        assert_eq!(v.get("temperature").unwrap(), &Json::Num(0.0));
        assert_eq!(v.get("max_tokens").unwrap(), &Json::Num(32.0));
        assert_eq!(v.get("stream").unwrap(), &Json::Bool(false));
    }

    #[test]
    fn extracts_the_first_choice_content() {
        let body = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"Київ"},"finish_reason":"length"}]}"#;
        assert_eq!(extract_answer(body).as_deref(), Some("Київ"));
        assert_eq!(extract_finish(body), "length");
        assert!(extract_answer("{}").is_none());
        assert!(extract_answer("not json").is_none());
        assert_eq!(extract_finish("{}"), "");
    }

    #[test]
    fn rows_round_trip_and_regressions_are_detected() {
        let base = vec![
            RunRow {
                id: "uk-fact-1".into(),
                category: "uk_fact".into(),
                verdict: Verdict::Pass,
                answer: "Київ".into(),
                finish: "stop".into(),
                secs: 1.0,
            },
            RunRow {
                id: "loop-1".into(),
                category: "loop_probe".into(),
                verdict: Verdict::Info,
                answer: "...".into(),
                finish: "stop".into(),
                secs: 2.0,
            },
            RunRow {
                id: "math-1".into(),
                category: "math".into(),
                verdict: Verdict::Fail,
                answer: "390".into(),
                finish: "stop".into(),
                secs: 3.0,
            },
        ];
        let mut now = base.clone();
        // uk-fact-1 regressed pass -> fail, loop-1 now hits the cap.
        now[0].verdict = Verdict::Fail;
        now[0].answer = "Киен".into();
        now[1].finish = "length".into();
        let regs = regressions(&base, &now);
        assert_eq!(regs.len(), 2, "{regs:?}");
        assert_eq!(regs[0].id, "uk-fact-1");
        assert_eq!(regs[0].kind, "gate");
        assert_eq!(regs[1].id, "loop-1");
        assert_eq!(regs[1].kind, "token-limit");
        // Staying failed or staying capped is not a new regression.
        assert!(regressions(&now, &now).is_empty());
        // Rows round-trip through JSONL.
        for row in &base {
            assert_eq!(parse_row(&row.to_jsonl()).unwrap(), *row);
        }
        assert!(parse_row(r#"{"id":"x","verdict":"weird"}"#).is_err());
    }

    #[test]
    fn jsonl_row_is_one_line_and_round_trips() {
        let row = RunRow {
            id: "math-1".into(),
            category: "math".into(),
            verdict: Verdict::Pass,
            answer: "391\n(17*23)".into(),
            finish: "length".into(),
            secs: 1.25,
        };
        let line = row.to_jsonl();
        assert!(!line.contains('\n'), "answer newline must be escaped");
        let v = parse_json(&line).unwrap();
        assert_eq!(v.get("id").unwrap().as_str(), Some("math-1"));
        assert_eq!(v.get("verdict").unwrap().as_str(), Some("pass"));
        assert_eq!(v.get("finish").unwrap().as_str(), Some("length"));
        assert_eq!(v.get("answer").unwrap().as_str(), Some("391\n(17*23)"));
    }
}
