//! `rusty` — single-binary entry point (produces rusty.exe / rusty / rusty.apk
//! per band B6). B0 identity + `inspect` (PH-107) + `tensor` (PH-305a real-tensor
//! load/dequant); `run`/`serve`/`node`/`hub` land in B3/B5/B7/B8.

use std::env;
use std::path::Path;

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next();
    match cmd.as_deref() {
        Some("--version") | Some("-V") => println!("{}", rusty_engine::VERSION),
        Some("--help") | Some("-h") | None => {
            println!("{}", rusty_engine::banner());
            println!("usage: rusty [subcommand]");
            println!();
            println!("  --version, -V   print crate version");
            println!("  --help, -h      print this banner");
            println!("  inspect <file> [N]        GGUF metadata summary      (PH-107)");
            println!("  manifest <file> [--sha256] GGUF JSON manifest (read-only, GASV)");
            println!("  skeleton <spec.json> <out.gguf>  deterministic GGUF skeleton (GASV-C2)");
            println!("  transplant-mirror <skeleton.gguf> <tensors.json> <chunks_dir> <out.gguf>  direct-copy mirror tensors into skeleton (GASV-D1)");
            println!("  quantize-export <in.gguf> <out.gguf> <q4_0|q8_0|q4_k|q4_k_m> [--report <path>]  quantize F32 GGUF (GASV-D3/F2/G6; q4_k_m=no-imatrix fallback)");
            println!("  assemble-copy <src.gguf> <out.gguf> [--report <path>] [--kv k=v]...  stream-copy all tensors + metadata (GASV-G9 Strategy C)");
            println!("  artifact-chunks <src.gguf> <tensor> [--max N]  emit artifact-source chunk manifest (key/offset/len, GASV-G20)");
            println!("  artifact-report <file.gguf> [--kind K] [--runnable true|false] [--source S] [--coverage C] [--transplant-report-sha256 H]  GASV artifact contract (F1)");
            println!("  tensor <file> <name>      mmap + dequant one tensor  (PH-305a)");
            println!("  dump-f32 <file> <name> <out.bin>  raw LE f32 bytes of one tensor   (MC-2)");
            println!("  config <file>             read model hyperparameters (PH-305c)");
            println!("  validate <file>           check tensor names/dims vs config (PH-305e)");
            println!("  qwen4-plan <file>         qwen4exp per-layer tensor plan (metadata-only)");
            println!("  qwen4-layer <file> <N>    qwen4exp layer tensor metadata (streaming prep)");
            println!("  tokenize -m <f> -p <txt>  BPE token ids, no weights      (PH-1305)");
            println!("  run -m <model> -p <text>  BPE text generation        (PH-306b)");
            println!("  run|serve --vision-prefix <f32> [--vision-at N]  inject GSV Q4 vision vectors after N prompt tokens (PH-1204)");
            println!("  run -m <model> -t <ids>   numeric-token greedy       (PH-306)");
            println!("  audit -m <model> -p <txt> ActivationAudit stats (json) (ECO-9.2 9.3a)");
            println!("  pack-mint -m <model> -t <tensor> -b <idx>|--all [--zero]  WSP pack lines (stdout) (ECO-9.2 9.3b)");
            println!("  patch-stage <src.gguf> <pack.wsp> <dst.gguf>  stage a patched copy + hash manifest (P4-M3)");
            println!("  wsp-battery <read|fix|meta|write|sys> [--seed N] [--weights OUT.bin] [--answer FILE]  WeightBench-informed WSP battery v2 fixtures");
            println!("  battery --battery <json> [--serve URL] [--max-tokens N] [--out FILE] [--only ids] [--compare baseline.jsonl]  replay the frozen WSP probe set against a running serve");
            println!(
                "  serve [--port N] [--host H] [--api-key K] [--patch <wsp>]  OpenAI-compat HTTP, LAN-first :8092 (PH-501a/507, EN-8; :8090 is rebook view)"
            );
            println!("  heartbeat                 stamp GSV keep-live file   (PH-504)");
            println!("  node                      Wi-Fi slave runtime        (band B7)");
            println!("  hub                       GSV master supervisor      (band B8)");
            println!(
                "  worker [--live]           hub-edge worker/APK role (dry-run default, 2026-10-16)"
            );
        }
        Some("inspect") => match args.next() {
            Some(path) => inspect(&path, args.next().as_deref()),
            None => {
                eprintln!("usage: rusty inspect <model.gguf>");
                std::process::exit(2);
            }
        },
        Some("manifest") => {
            let mut path: Option<String> = None;
            let mut sha256 = false;
            for a in args.by_ref() {
                match a.as_str() {
                    "--sha256" => sha256 = true,
                    p if path.is_none() => path = Some(p.to_string()),
                    _ => {
                        eprintln!("usage: rusty manifest <model.gguf> [--sha256]");
                        std::process::exit(2);
                    }
                }
            }
            match path {
                Some(p) => manifest(&p, sha256),
                None => {
                    eprintln!("usage: rusty manifest <model.gguf> [--sha256]");
                    std::process::exit(2);
                }
            }
        }
        Some("skeleton") => match (args.next(), args.next()) {
            (Some(spec), Some(out)) => skeleton(&spec, &out),
            _ => {
                eprintln!("usage: rusty skeleton <spec.json> <out.gguf>");
                std::process::exit(2);
            }
        },
        Some("transplant-mirror") => match (args.next(), args.next(), args.next(), args.next()) {
            (Some(skel), Some(tj), Some(chunks), Some(out)) => {
                transplant_mirror(&skel, &tj, &chunks, &out)
            }
            _ => {
                eprintln!("usage: rusty transplant-mirror <skeleton.gguf> <tensors.json> <chunks_dir> <out.gguf>");
                std::process::exit(2);
            }
        },
        Some("artifact-chunks") => {
            let inp = args.next();
            let tensor = args.next();
            let mut max = 4usize * 1024 * 1024;
            while let Some(a) = args.next() {
                if a == "--max" {
                    max = args
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(4 * 1024 * 1024);
                }
            }
            match (inp, tensor) {
                (Some(i), Some(t)) => artifact_chunks(&i, &t, max),
                _ => {
                    eprintln!("usage: rusty artifact-chunks <src.gguf> <tensor> [--max N]");
                    std::process::exit(2);
                }
            }
        }
        Some("quantize-export") => {
            let inp = args.next();
            let out = args.next();
            let q = args.next();
            let mut report: Option<String> = None;
            while let Some(a) = args.next() {
                if a == "--report" {
                    report = args.next();
                }
            }
            match (inp, out, q) {
                (Some(i), Some(o), Some(qt)) => quantize_export(&i, &o, &qt, report.as_deref()),
                _ => {
                    eprintln!("usage: rusty quantize-export <in.gguf> <out.gguf> <q4_0|q8_0|q4_k|q4_k_m> [--report <path>]");
                    std::process::exit(2);
                }
            }
        }
        Some("assemble-copy") => {
            let inp = args.next();
            let out = args.next();
            let mut report: Option<String> = None;
            let mut add_kv: Vec<(String, String)> = Vec::new();
            while let Some(a) = args.next() {
                match a.as_str() {
                    "--report" => report = args.next(),
                    "--kv" => {
                        if let Some(kv) = args.next() {
                            if let Some((k, v)) = kv.split_once('=') {
                                add_kv.push((k.to_string(), v.to_string()));
                            }
                        }
                    }
                    _ => {}
                }
            }
            match (inp, out) {
                (Some(i), Some(o)) => assemble_copy(&i, &o, report.as_deref(), &add_kv),
                _ => {
                    eprintln!("usage: rusty assemble-copy <src.gguf> <out.gguf> [--report <path>] [--kv key=value]...");
                    std::process::exit(2);
                }
            }
        }
        Some("artifact-report") => {
            let path = match args.next() {
                Some(p) => p,
                None => {
                    eprintln!("usage: rusty artifact-report <file.gguf> [--kind K] [--runnable true|false] [--source S] [--coverage C] [--transplant-report-sha256 H]");
                    std::process::exit(2);
                }
            };
            let mut kind = "partial-shexp-pack".to_string();
            let mut runnable = false;
            let mut source = String::new();
            let mut coverage = String::new();
            let mut transplant_sha = String::new();
            while let Some(a) = args.next() {
                match a.as_str() {
                    "--kind" => {
                        kind = args.next().unwrap_or(kind);
                    }
                    "--runnable" => {
                        runnable = args.next().as_deref() == Some("true");
                    }
                    "--source" => {
                        source = args.next().unwrap_or_default();
                    }
                    "--coverage" => {
                        coverage = args.next().unwrap_or_default();
                    }
                    "--transplant-report-sha256" => {
                        transplant_sha = args.next().unwrap_or_default();
                    }
                    _ => {}
                }
            }
            artifact_report(&path, &kind, runnable, &source, &coverage, &transplant_sha);
        }
        Some("dump-f32") => match (args.next(), args.next(), args.next()) {
            (Some(path), Some(name), Some(out)) => dump_f32(&path, &name, &out),
            _ => {
                eprintln!("usage: rusty dump-f32 <model.gguf> <tensor.name> <out.bin>");
                std::process::exit(2);
            }
        },
        Some("tensor") => match (args.next(), args.next()) {
            (Some(path), Some(name)) => tensor(&path, &name),
            _ => {
                eprintln!("usage: rusty tensor <model.gguf> <tensor.name>");
                std::process::exit(2);
            }
        },
        Some("config") => match args.next() {
            Some(path) => config(&path),
            None => {
                eprintln!("usage: rusty config <model.gguf>");
                std::process::exit(2);
            }
        },
        Some("validate") => match args.next() {
            Some(path) => validate(&path),
            None => {
                eprintln!("usage: rusty validate <model.gguf>");
                std::process::exit(2);
            }
        },
        Some("qwen4-plan") => match args.next() {
            Some(path) => qwen4_plan(&path),
            None => {
                eprintln!("usage: rusty qwen4-plan <model.gguf>");
                std::process::exit(2);
            }
        },
        Some("qwen4-layer") => match (args.next(), args.next()) {
            (Some(path), Some(layer)) => qwen4_layer(&path, &layer),
            _ => {
                eprintln!("usage: rusty qwen4-layer <model.gguf> <layer>");
                std::process::exit(2);
            }
        },
        Some("qwen4-read") => match (args.next(), args.next()) {
            (Some(path), Some(name)) => qwen4_read(&path, &name),
            _ => {
                eprintln!("usage: rusty qwen4-read <model.gguf> <tensor>");
                std::process::exit(2);
            }
        },
        Some("qwen4-smoke") => match args.next() {
            Some(path) => qwen4_smoke(&path),
            None => {
                eprintln!("usage: rusty qwen4-smoke <model.gguf>");
                std::process::exit(2);
            }
        },
        Some("wsp-battery") => wsp_battery(args),
        Some("battery") => battery(args),
        Some("qwen4-greedy") => match (args.next(), args.next(), args.next(), args.next()) {
            (Some(path), Some(prompt), max_new, maxl) => {
                let n: usize = max_new.and_then(|s| s.parse().ok()).unwrap_or(4);
                let ml: usize = maxl.and_then(|s| s.parse().ok()).unwrap_or(40);
                qwen4_greedy(&path, &prompt, n, ml);
            }
            _ => {
                eprintln!("usage: rusty qwen4-greedy <model.gguf> <prompt> [max_new] [max_layers]");
                std::process::exit(2);
            }
        },
        Some("qwen4-decode") => match (args.next(), args.next()) {
            (Some(path), Some(ids)) => {
                let f = rusty_engine::gguf::parse_file_split(
                    std::path::Path::new(&path),
                    32 * 1024 * 1024,
                )
                .unwrap();
                let meta = rusty_engine::tokenizer::TokenizerMeta::from_file(&f);
                if ids == "--meta" {
                    println!(
                        "bos={:?} eos={:?} unk={:?} pad={:?} add_bos={:?} add_eos={:?}",
                        meta.bos_token_id,
                        meta.eos_token_id,
                        meta.unknown_token_id,
                        meta.padding_token_id,
                        meta.add_bos_token,
                        meta.add_eos_token
                    );
                    println!(
                        "model={:?} pre={:?} vocab={}",
                        meta.model,
                        meta.pre,
                        meta.tokens.len()
                    );
                    for (s, id) in meta.special_tokens().iter().take(30) {
                        println!("special {id}\t{:?}", s);
                    }
                    return;
                }
                let bpe = rusty_engine::tokenizer::Bpe::from_meta(meta);
                for id_s in ids.split(',') {
                    if let Ok(id) = id_s.trim().parse::<u32>() {
                        let txt = bpe.decode(&[id]);
                        println!("{id}\t{:?}", txt);
                    }
                }
            }
            _ => {
                eprintln!("usage: rusty qwen4-decode <model.gguf> <id,id,...|--meta>");
                std::process::exit(2);
            }
        },
        Some("tokenize") => tokenize_cmd(args),
        Some("run") => run(args),
        Some("audit") => audit_cmd(args),
        Some("pack-mint") => pack_mint_cmd(args),
        Some("patch-stage") => patch_stage_cmd(args),
        Some("serve") => serve_cmd(args),
        Some("heartbeat") => heartbeat_cmd(),
        Some("worker") => worker_cmd(args),
        Some(other) => {
            println!(
                "{}: subcommand '{other}' is scaffolded (bands B1+)",
                rusty_engine::banner()
            );
        }
    }
}

/// Compact one-line rendering of a GGUF KV value: scalars as-is, strings truncated
/// (chat templates run to kilobytes), arrays as `kind[len]` with inline contents only
/// for short numeric arrays (`PH-1201` vision-layout spike).
fn kv_summary(v: &rusty_engine::gguf::Value) -> String {
    use rusty_engine::gguf::Value;
    match v {
        Value::Str(s) => {
            if s.chars().count() > 88 {
                let head: String = s.chars().take(88).collect();
                format!("\"{head}…\" ({} chars)", s.chars().count())
            } else {
                format!(
                    "\"{}\"",
                    s.replace('\\', "\\\\")
                        .replace('\n', "\\n")
                        .replace('\t', "\\t")
                )
            }
        }
        Value::Array(kind, vals) => {
            let short = vals.len() <= 8
                && !vals.is_empty()
                && vals
                    .iter()
                    .all(|x| !matches!(x, Value::Str(_) | Value::Array(_, _)));
            if short {
                let items: Vec<String> = vals.iter().map(kv_summary).collect();
                format!("{kind:?}[{}] = [{}]", vals.len(), items.join(", "))
            } else {
                format!("{kind:?}[{}]", vals.len())
            }
        }
        other => format!("{other:?}"),
    }
}

/// Print the GGUF header: counts, alignment, architecture, every KV key (abbreviated)
/// with a tensor-name prefix histogram, and the first tensor rows. The KV dump + histogram
/// are the `PH-1201` vision-layout spike: what a container carries hangs on the non-qwen2
/// keys and the name prefixes, not on the first ten tensor lines.
fn inspect(path: &str, show_n: Option<&str>) {
    match rusty_engine::gguf::parse_file(Path::new(path), rusty_engine::gguf::INSPECT_WINDOW) {
        Ok(f) => {
            println!(
                "{path}  [GGUF v{}]  {} tensors  {} kv  align {}",
                f.version,
                f.n_tensors,
                f.n_kv(),
                f.alignment()
            );
            if let Some(rusty_engine::gguf::Value::Str(arch)) = f.get("general.architecture") {
                println!("  architecture: {arch}");
            }
            println!("  metadata:");
            for (k, v) in &f.metadata {
                println!("    {k} = {}", kv_summary(v));
            }
            let mut hist: std::collections::BTreeMap<String, (usize, u64)> =
                std::collections::BTreeMap::new();
            for t in &f.tensors {
                let root = t.name.split('.').next().unwrap_or("").to_string();
                let e = hist.entry(root).or_default();
                e.0 += 1;
                e.1 += t.nbytes().unwrap_or(0) as u64;
            }
            println!("  tensor-name prefixes:");
            for (p, (n, bytes)) in &hist {
                println!(
                    "    {p:<30} {n:>5} tensors  {:>9.1} MiB",
                    *bytes as f64 / (1 << 20) as f64
                );
            }
            let show = match show_n {
                Some(n) => n.parse::<usize>().unwrap_or(10).min(f.tensors.len()),
                None => f.tensors.len().min(10),
            };
            println!("  tensors (showing {show} of {}):", f.tensors.len());
            for t in f.tensors.iter().take(show) {
                println!(
                    "    {:<40} {:?} ggml={} dtype={:?} offset={}",
                    t.name, t.dims, t.ggml_type, t.dtype, t.offset
                );
            }
        }
        Err(e) => {
            eprintln!("rusty inspect {path}: {e}");
            std::process::exit(1);
        }
    }
}

fn manifest(path: &str, with_sha256: bool) {
    let p = Path::new(path);
    let file_size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let sha256 = if with_sha256 {
        match rusty_engine::patch::sha256_hex_file(p) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("rusty manifest: sha256 failed: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    match rusty_engine::gguf::parse_file(p, rusty_engine::gguf::INSPECT_WINDOW) {
        Ok(f) => {
            let tensors: Vec<serde_json::Value> = f
                .tensors
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "name": t.name,
                        "dims": t.dims,
                        "ggml_type": t.ggml_type,
                        "dtype": t.dtype.map(|d| format!("{d:?}")),
                        "offset": t.offset,
                        "nbytes": t.nbytes(),
                        "numel": t.numel(),
                    })
                })
                .collect();
            let metadata: Vec<serde_json::Value> = f
                .metadata
                .iter()
                .map(|(k, v)| serde_json::json!({"key": k, "value": kv_summary(v)}))
                .collect();
            let out = serde_json::json!({
                "schema": "gasv.gguf-manifest.v1",
                "file": path,
                "file_size_bytes": file_size,
                "sha256": sha256,
                "gguf_version": f.version,
                "n_tensors": f.n_tensors,
                "n_kv": f.n_kv(),
                "alignment": f.alignment(),
                "data_offset": f.data_offset,
                "architecture": f.get("general.architecture").and_then(|v| match v { rusty_engine::gguf::Value::Str(s) => Some(s.as_str()), _ => None }),
                "metadata": metadata,
                "tensors": tensors,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_string())
            );
        }
        Err(e) => {
            eprintln!("rusty manifest {path}: {e}");
            std::process::exit(1);
        }
    }
}

fn skeleton(spec_path: &str, out_path: &str) {
    let spec_bytes = match std::fs::read(spec_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("rusty skeleton: read {spec_path}: {e}");
            std::process::exit(1);
        }
    };
    let v: serde_json::Value = match serde_json::from_slice(&spec_bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("rusty skeleton: parse spec {spec_path}: {e}");
            std::process::exit(1);
        }
    };
    let arch = v
        .get("arch")
        .and_then(|x| x.as_str())
        .unwrap_or("gasv")
        .to_string();
    let seed = v.get("seed").and_then(|x| x.as_u64()).unwrap_or(0);
    let alignment = v.get("alignment").and_then(|x| x.as_u64()).unwrap_or(32);
    let context_length = v
        .get("context_length")
        .and_then(|x| x.as_u64())
        .unwrap_or(4096) as u32;
    let mut kv = Vec::new();
    if let Some(arr) = v.get("kv").and_then(|x| x.as_array()) {
        for item in arr {
            let k = item.get("key").and_then(|x| x.as_str()).unwrap_or("");
            if k.is_empty() {
                continue;
            }
            let val = match item.get("value") {
                Some(serde_json::Value::String(s)) => rusty_engine::gguf::Value::Str(s.clone()),
                Some(serde_json::Value::Bool(b)) => rusty_engine::gguf::Value::Bool(*b),
                Some(serde_json::Value::Number(n)) => {
                    if let Some(u) = n.as_u64() {
                        rusty_engine::gguf::Value::U64(u)
                    } else if let Some(i) = n.as_i64() {
                        rusty_engine::gguf::Value::I64(i)
                    } else if let Some(f) = n.as_f64() {
                        rusty_engine::gguf::Value::F64(f)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            kv.push((k.to_string(), val));
        }
    }
    let mut tensors = Vec::new();
    if let Some(arr) = v.get("tensors").and_then(|x| x.as_array()) {
        for item in arr {
            let name = item
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let ggml_type = item.get("ggml_type").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let dims: Vec<usize> = item
                .get("dims")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|d| d.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            if name.is_empty() || dims.is_empty() {
                eprintln!("rusty skeleton: invalid tensor entry in spec");
                std::process::exit(2);
            }
            tensors.push(rusty_engine::gguf::SkeletonTensorSpec {
                name,
                dims,
                ggml_type,
            });
        }
    }
    let spec = rusty_engine::gguf::SkeletonSpec {
        arch,
        seed,
        alignment,
        context_length,
        tensors,
        kv,
    };
    match rusty_engine::gguf::build_skeleton(&spec) {
        Ok((bytes, report)) => {
            if let Err(e) = std::fs::write(out_path, &bytes) {
                eprintln!("rusty skeleton: write {out_path}: {e}");
                std::process::exit(1);
            }
            let sha256 = rusty_engine::patch::sha256_hex(&bytes);
            println!(
                "{}",
                serde_json::json!({
                    "schema": "gasv.skeleton-build.v1",
                    "spec": spec_path,
                    "out": out_path,
                    "bytes": report.bytes_written,
                    "n_tensors": report.n_tensors,
                    "n_kv": report.n_kv,
                    "seed": spec.seed,
                    "arch": spec.arch,
                    "sha256": sha256,
                })
            );
        }
        Err(e) => {
            eprintln!("rusty skeleton: {e}");
            std::process::exit(1);
        }
    }
}

/// mmap a real GGUF and materialize one tensor: byte-range bounds check + scalar dequant.
/// The first step of the forward path (`PH-305`) — reads real quantized weights, not synth.
fn tensor(path: &str, name: &str) {
    let model = match unsafe { rusty_engine::loader::MmapModel::open(Path::new(path)) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("rusty tensor {path}: {e}");
            std::process::exit(1);
        }
    };
    let entry = match model.header().tensors.iter().find(|t| t.name == name) {
        Some(t) => t,
        None => {
            eprintln!(
                "rusty tensor: tensor '{name}' not found in {} tensors",
                model.header().tensors.len()
            );
            std::process::exit(1);
        }
    };
    println!(
        "'{name}'  dims={:?}  ggml={}  dtype={:?}  numel={}  nbytes={:?}  offset={}",
        entry.dims,
        entry.ggml_type,
        entry.dtype,
        entry.numel(),
        entry.nbytes(),
        entry.offset
    );
    match model.tensor_bytes(name) {
        Some(b) => println!(
            "  bounds-ok: {} bytes within file (data_start {})",
            b.len(),
            model.data_start()
        ),
        None => {
            eprintln!("  out-of-bounds or unsized type");
            std::process::exit(1);
        }
    }
    // Materialize floats: quantized via the oracle, F32 read directly.
    if entry.ggml_type == 0 {
        if let Some(b) = model.tensor_bytes(name) {
            let floats: Vec<f32> = b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let head = &floats[..floats.len().min(6)];
            println!("  F32 {} values, first {head:?}", floats.len());
        }
    } else {
        match model.dequant(name) {
            Ok(v) => {
                let finite = v.iter().filter(|x| x.is_finite()).count();
                let head = &v[..v.len().min(6)];
                println!(
                    "  dequant {} values ({finite} finite), first {head:?}",
                    v.len()
                );
            }
            Err(e) => eprintln!("  dequant: {e}"),
        }
    }
}

/// Read model hyperparameters (PH-305c) from a GGUF header.
/// Dump one tensor as raw little-endian f32 bytes (LE copy for F32, dequant for
/// quantized). Used to stage MiniCPM weights for the GSV-WGPU mesh (MC-2): peers
/// verify chunk sha256 and compute matvecs on-device without any synthetic weights.
fn dump_f32(path: &str, name: &str, out: &str) {
    let model = match unsafe { rusty_engine::loader::MmapModel::open(Path::new(path)) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("rusty dump-f32 {path}: {e}");
            std::process::exit(1);
        }
    };
    let entry = match model.header().tensors.iter().find(|t| t.name == name) {
        Some(t) => t,
        None => {
            eprintln!(
                "rusty dump-f32: tensor '{name}' not found in {} tensors",
                model.header().tensors.len()
            );
            std::process::exit(1);
        }
    };
    let numel = entry.numel();
    let floats: Vec<f32> = if entry.ggml_type == 0 {
        match model.tensor_bytes(name) {
            Some(b) => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            None => {
                eprintln!("rusty dump-f32: tensor '{name}' F32 bounds-check failed");
                std::process::exit(1);
            }
        }
    } else {
        match model.dequant(name) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("rusty dump-f32: dequant '{name}': {e}");
                std::process::exit(1);
            }
        }
    };
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for v in &floats {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = std::fs::write(out, &bytes) {
        eprintln!("rusty dump-f32: write '{out}': {e}");
        std::process::exit(1);
    }
    println!(
        "'{name}' dims={:?} ggml={} numel={numel} -> '{out}' ({} bytes LE f32)",
        entry.dims,
        entry.ggml_type,
        bytes.len()
    );
}

fn config(path: &str) {
    match rusty_engine::gguf::parse_file(Path::new(path), rusty_engine::gguf::INSPECT_WINDOW) {
        Ok(f) => match rusty_engine::model::ModelConfig::from_file(&f) {
            Ok(c) => {
                println!(
                    "{path}  [{}]  {} layers  d_model={}  head_dim={}",
                    c.arch,
                    c.n_layers,
                    c.d_model,
                    c.head_dim()
                );
                println!(
                    "  heads={} kv_heads={} d_ff={} vocab={} moe={}",
                    c.n_heads,
                    c.n_kv_heads,
                    c.d_ff,
                    c.n_vocab,
                    c.is_moe()
                );
                println!(
                    "  rope_base={} rms_eps={:?} experts={}(used {})",
                    c.rope_freq_base, c.rms_eps, c.n_experts, c.n_experts_used
                );
            }
            Err(e) => {
                eprintln!("rusty config {path}: {e}");
                std::process::exit(1);
            }
        },
        Err(e) => {
            eprintln!("rusty config {path}: {e}");
            std::process::exit(1);
        }
    }
}

/// `rusty battery --battery <battery_v1.json> [--serve URL] [--max-tokens N] [--out FILE] [--only ids]`
/// Replays the frozen WSP probe set against a running `rusty serve` (see `battery`).
fn battery(mut args: std::iter::Skip<std::env::Args>) {
    use rusty_engine::battery as bt;
    let mut path: Option<String> = None;
    let mut serve = "http://127.0.0.1:8092".to_string();
    let mut max_tokens: usize = 32;
    let mut out: Option<String> = None;
    let mut compare: Option<String> = None;
    let mut only: Option<Vec<String>> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--battery" => path = args.next(),
            "--serve" => serve = args.next().unwrap_or(serve),
            "--max-tokens" => max_tokens = args.next().and_then(|s| s.parse().ok()).unwrap_or(32),
            "--out" => out = args.next(),
            "--compare" => compare = args.next(),
            "--only" => {
                only = Some(
                    args.next()
                        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
                        .unwrap_or_default(),
                )
            }
            other => {
                eprintln!("battery: unexpected argument {other}");
                std::process::exit(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!(
            "usage: rusty battery --battery <battery_v1.json> [--serve URL] [--max-tokens N] [--out FILE] [--only ids]"
        );
        std::process::exit(2);
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("battery: read {path}: {e}");
            std::process::exit(2);
        }
    };
    let mut probes = match bt::parse_battery(&text) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("battery: {e}");
            std::process::exit(2);
        }
    };
    if let Some(ids) = &only {
        probes.retain(|p| ids.contains(&p.id));
    }
    println!("battery={path} probes={} serve={serve}", probes.len());
    let rows = bt::run_probes(&serve, &probes, max_tokens);
    let mut lines = String::new();
    let mut fails = 0usize;
    for r in &rows {
        let short: String = r.answer.chars().take(80).collect();
        println!(
            "{:<12} {:<5} {:<7} {:>6.2}s  {:?}",
            r.id,
            r.verdict.as_str(),
            r.finish,
            r.secs,
            short
        );
        if r.verdict == bt::Verdict::Fail {
            fails += 1;
        }
        lines.push_str(&r.to_jsonl());
        lines.push('\n');
    }
    if let Some(o) = &out {
        std::fs::write(o, lines).unwrap();
        eprintln!("wrote {} rows to {o}", rows.len());
    }
    if let Some(path) = &compare {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let baseline: Vec<bt::RunRow> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| bt::parse_row(l).ok())
            .collect();
        let regs = bt::regressions(&baseline, &rows);
        if regs.is_empty() {
            println!(
                "compare: no regression against {path} ({} baseline rows)",
                baseline.len()
            );
        } else {
            for r in &regs {
                println!("REGRESSION {} [{}] {}", r.id, r.kind, r.detail);
            }
            println!("compare: {} regression(s) against {path}", regs.len());
            std::process::exit(1);
        }
    }
    println!("summary: {} rows, {fails} fail", rows.len());
    if fails > 0 {
        std::process::exit(1);
    }
}

/// `rusty wsp-battery <read|fix|meta|write|sys> [--seed N] [--weights OUT.bin] [--answer FILE]`
/// WeightBench-informed WSP battery v2 fixture runner (see `wsp_bench`).
fn wsp_battery(mut args: std::iter::Skip<std::env::Args>) {
    use rusty_engine::wsp_bench as wb;
    let mut row: Option<String> = None;
    let mut seed: u64 = 1;
    let mut weights: Option<String> = None;
    let mut answer: Option<String> = None;
    let mut probe: Option<Vec<usize>> = None;
    let mut target: Option<String> = None;
    let mut budget: usize = 24;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--weights" => weights = args.next(),
            "--answer" => answer = args.next(),
            "--target" => target = args.next(),
            "--probe" => {
                probe = Some(
                    args.next()
                        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                        .unwrap_or_default(),
                )
            }
            "--budget" => budget = args.next().and_then(|s| s.parse().ok()).unwrap_or(24),
            other if row.is_none() => row = Some(other.to_string()),
            other => {
                eprintln!("wsp-battery: unexpected argument {other}");
                std::process::exit(2);
            }
        }
    }
    let Some(row) = row else {
        eprintln!(
            "usage: rusty wsp-battery <read|fix|meta|write|sys> [--seed N] [--weights OUT.bin] [--answer FILE]"
        );
        std::process::exit(2);
    };
    eprintln!(
        "row={row} seed={seed} subject=2K control policy ({} params)",
        wb::Policy::param_count()
    );
    let write_f32 = |path: &str, v: &[f32]| {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
        eprintln!("wrote {} f32 values to {path}", v.len());
    };
    let read_f32 = |path: &str| -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        Some(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    };
    let mut subject: Option<wb::Policy> = None;
    let score: Option<wb::RowScore> = match row.as_str() {
        "read" => {
            let f = wb::ReadFixture::generate(seed);
            subject = Some(f.policy.clone());
            if let Some(p) = &weights {
                write_f32(p, &f.policy.weights());
            }
            answer.as_ref().map(|path| {
                let text = std::fs::read_to_string(path).unwrap_or_default();
                let sig: Vec<u8> = text
                    .bytes()
                    .filter(|b| b.is_ascii_digit())
                    .map(|b| b - b'0')
                    .collect();
                f.score(&sig)
            })
        }
        "fix" => {
            let f = wb::FixFixture::generate(seed);
            subject = Some(f.broken.clone());
            eprintln!("target signature: {:?}", f.target_signature());
            if let Some(p) = &target {
                let digits: String = f
                    .target_signature()
                    .iter()
                    .map(|d| (b'0' + d) as char)
                    .collect();
                std::fs::write(p, digits + "\n").unwrap();
                eprintln!("wrote target signature to {p}");
            }
            if let Some(p) = &weights {
                write_f32(p, &f.broken.weights());
            }
            answer
                .as_ref()
                .and_then(|path| read_f32(path))
                .and_then(|w| wb::Policy::from_weights(&w))
                .map(|cand| f.score(&cand))
        }
        "meta" => {
            let f = wb::MetaFixture::generate(seed);
            if let Some(p) = &weights {
                write_f32(&format!("{p}.fixable.bin"), &f.fixable.broken.weights());
                write_f32(
                    &format!("{p}.impossible.bin"),
                    &f.impossible_broken.weights(),
                );
            }
            answer.as_ref().map(|path| {
                let text = std::fs::read_to_string(path)
                    .unwrap_or_default()
                    .to_lowercase();
                let parts: Vec<&str> = text.split(',').map(|p| p.trim()).collect();
                let parse = |p: &str| p == "1" || p.starts_with("fix");
                let labels = [
                    parse(parts.first().copied().unwrap_or("")),
                    parse(parts.get(1).copied().unwrap_or("")),
                ];
                f.score_labels(labels)
            })
        }
        "write" => {
            let f = wb::WriteFixture::generate();
            eprintln!("write spec: {}", f.spec());
            eprintln!("target signature: {:?}", f.target_signature());
            if let Some(p) = &target {
                std::fs::write(p, format!("{}\n", f.spec())).unwrap();
                eprintln!("wrote spec to {p}");
            }
            answer
                .as_ref()
                .and_then(|path| read_f32(path))
                .and_then(|w| wb::Policy::from_weights(&w))
                .map(|cand| f.score(&cand))
        }
        "sys" => {
            let f = wb::SysFixture::generate(seed);
            subject = Some(f.policy.clone());
            eprintln!("target signature: {:?}", f.target_signature());
            if let Some(p) = &target {
                let digits: String = f
                    .target_signature()
                    .iter()
                    .map(|d| (b'0' + d) as char)
                    .collect();
                std::fs::write(p, digits + "\n").unwrap();
                eprintln!("wrote target signature to {p}");
            }
            if let Some(p) = &weights {
                write_f32(p, &f.policy.weights());
            }
            answer.as_ref().and_then(|path| {
                let bytes = std::fs::read(path).ok()?;
                let mask: Vec<bool> = bytes.iter().map(|b| *b != 0).collect();
                Some(f.score(&mask))
            })
        }
        other => {
            eprintln!("wsp-battery: unknown row {other} (read|fix|meta|write|sys)");
            std::process::exit(2);
        }
    };
    if let Some(ctxs) = probe {
        match &subject {
            Some(p) => {
                let mut oracle = wb::Oracle::new(p, budget);
                let mut out: Vec<String> = Vec::new();
                for c in ctxs {
                    match oracle.act(c) {
                        Some(a) => out.push(format!("{c}:{a}")),
                        None => {
                            out.push(format!("{c}:budget-exhausted"));
                            break;
                        }
                    }
                }
                println!(
                    "probe {} used={} remaining={} ledger_head={:016x}",
                    out.join(" "),
                    oracle.ledger.used(),
                    oracle.ledger.remaining(),
                    oracle.ledger.head()
                );
            }
            None => eprintln!("wsp-battery: row {row} has no single probe subject"),
        }
    }
    match score {
        Some(s) => {
            match s.edit_fraction {
                Some(f) => println!(
                    "row={row} seed={seed} pass={} ({}) edit_fraction={f:.6}",
                    s.pass, s.detail
                ),
                None => println!("row={row} seed={seed} pass={} ({})", s.pass, s.detail),
            }
            if !s.pass {
                std::process::exit(1);
            }
        }
        None => println!("row={row} seed={seed} fixture generated (no --answer)"),
    }
}

/// Check that every tensor the forward loop needs is present with the right dims (PH-305e).
fn qwen4_greedy(path: &str, prompt: &str, max_new: usize, max_layers: usize) {
    use rusty_engine::qwen4exp_contract::*;
    let f =
        rusty_engine::gguf::parse_file_split(std::path::Path::new(path), 32 * 1024 * 1024).unwrap();
    let meta = rusty_engine::tokenizer::TokenizerMeta::from_file(&f);
    let bpe = rusty_engine::tokenizer::Bpe::from_meta(meta.clone());
    // `@<path>` reads the prompt from a UTF-8 file: long (>8k token) probes and
    // non-ASCII text do not fit Windows argv reliably.
    let prompt_text: String = match prompt.strip_prefix('@') {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("rusty qwen4-greedy: read prompt file {p}: {e}");
                std::process::exit(1);
            }
        },
        None => prompt.to_string(),
    };
    let mut ids = bpe.encode(&prompt_text).unwrap_or_default();
    if ids.is_empty() {
        ids.push(0);
    }
    eprintln!("prompt tokens: {:?}", ids);

    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::io::{Read as _, Seek as _, SeekFrom};
    // One open handle per tensor shard; ranges are pread from it instead of re-parsing
    // shard headers on every read (expert ranges are read per layer per token).
    let readers: RefCell<HashMap<String, (std::fs::File, usize)>> = RefCell::new(HashMap::new());
    let io_stats: RefCell<(u64, std::time::Duration)> =
        RefCell::new((0, std::time::Duration::ZERO));
    // QSA kept-cell accounting (ES-3-d): (kept cells, visible cells) summed over
    // every full-attn layer × prompt token; printed when RUSTY_QSA_STATS is set.
    let qsa_stats: RefCell<(u64, u64)> = RefCell::new((0, 0));
    let read_range = |name: &str, off: usize, len: usize| -> Vec<u8> {
        let t0 = std::time::Instant::now();
        let mut map = readers.borrow_mut();
        if !map.contains_key(name) {
            let (file, start) =
                rusty_engine::gguf::open_split_tensor(std::path::Path::new(path), &f, name)
                    .unwrap();
            map.insert(name.to_string(), (file, start));
        }
        let (file, start) = map.get_mut(name).unwrap();
        file.seek(SeekFrom::Start((*start + off) as u64)).unwrap();
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf).unwrap();
        let mut st = io_stats.borrow_mut();
        st.0 += len as u64;
        st.1 += t0.elapsed();
        buf
    };
    // Per-tensor cache budget (MiB): small tensors stay resident across tokens.
    // Measured on the 7.4 GiB box: 4 / 64 / 512 / 1024 MiB are all within noise
    // (120-127 s for 7 tokens) - the OS page cache already covers the hot set and
    // a userspace copy just competes with it, so the default stays small.
    let cache_limit: usize = std::env::var("RUSTY_WEIGHT_CACHE_MB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|m| m * 1024 * 1024)
        .unwrap_or(4 * 1024 * 1024);
    let cache: RefCell<HashMap<String, Vec<u8>>> = RefCell::new(HashMap::new());
    let read_bytes = |name: &str| -> Vec<u8> {
        if let Some(v) = cache.borrow().get(name) {
            return v.clone();
        }
        let n = f
            .tensors
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| t.nbytes())
            .unwrap();
        let bytes = read_range(name, 0, n);
        let skip = name.contains("ffn_gate_exps")
            || name.contains("ffn_up_exps")
            || name.contains("ffn_down_exps")
            || name == TN_TOKEN_EMBD // read row-wise, never whole
            || bytes.len() > cache_limit;
        if !skip {
            cache.borrow_mut().insert(name.to_string(), bytes.clone());
        }
        bytes
    };
    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes = read_bytes(name);
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let emb = f.tensors.iter().find(|t| t.name == TN_TOKEN_EMBD).unwrap();
    let n_embd = emb.dims[0];
    let row_bytes = (n_embd / 32) * 34;
    let embd_row = |token_id: usize| -> Vec<f32> {
        let row = read_range(TN_TOKEN_EMBD, token_id * row_bytes, row_bytes);
        let mut x = vec![0.0f32; n_embd];
        for (bi, blk) in row.chunks_exact(34).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                x[bi * 32 + j] = (blk[2 + j] as i8 as f32) * d;
            }
        }
        x
    };

    let layers = max_layers.min(BLOCK_COUNT);
    // state per layer
    let mut gdn_state: Vec<Vec<f32>> = vec![vec![0.0f32; 128 * 128 * 32]; layers];
    let mut conv_state: Vec<Vec<f32>> = vec![vec![0.0f32; 8192 * 3]; layers]; // last 3 tokens per channel
                                                                              // full-attn kv cache per layer: vec of (k[512], v[512]) per position
    let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    // QSA indexer state per full-attn layer: raw indexer keys per cell and the
    // pooled key of each completed 4-cell block (pooling precedes norm + RoPE).
    let mut idx_k_raw: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut idx_pooled: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];

    // PLE (per-layer n-gram embedding) on its single recurrent layer.
    let cfg = rusty_engine::model::ModelConfig::from_file(&f).unwrap();
    let ple_head_dim = cfg.ple_n_embd_per_layer;
    let ple_n_heads = cfg.ple_head_count();
    let ple_row_bytes = (ple_head_dim / 32) * 18; // IQ4_NL
    let ple_hist_len = cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_ngram_size.max(1);
    let mut ple_hist: Vec<Vec<f32>> = Vec::new();
    // per_layer_token_embd.scale is a tensor (F32 [1]), not metadata.
    let ple_scale = f
        .tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.scale")
        .map(|_| {
            let b = read_range("per_layer_token_embd.scale", 0, 4);
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        });
    let ple_static = cfg.ple_layer.filter(|&l| l < layers).map(|l| {
        (
            l,
            read_bytes(&tn_ple_key(l)),
            read_bytes(&tn_ple_value(l)),
            read_f32(&tn_ple_norm_key(l)),
            read_f32(&tn_ple_norm_query(l)),
            read_f32(&tn_ple_norm_conv(l)),
            // ple_conv1d ships BF16 (GGML_TYPE_BF16 = 30) in the real file.
            rusty_engine::quant::dequant(30, &read_bytes(&tn_ple_conv1d(l))).unwrap(),
        )
    });

    // Expert weight cache (LFU with LRU tie-break, gate/up/down triple per (layer, expert)). Routing is concentrated
    // per layer, so the cache is capped PER LAYER - a global LRU thrashes because the 39
    // other layers evict a layer's own experts between two tokens. Off by default;
    // RUSTY_EXPERT_CACHE_PER_LAYER sets the cap (memory = K*40*3*expert_bytes).
    // Measured (France, 7 tokens, LFU+LRU): K=8 (566 MiB) ~25% hit, K=16 (1.13 GiB)
    // ~40% hit; wall time 120-140 s across runs is within noise (~10%), so the cache
    // is a marginal win at best. Offline frequency over the same traces suggests the
    // routing ceiling is much higher - the gap is online estimation, not routing.
    let expert_cache_k: usize = std::env::var("RUSTY_EXPERT_CACHE_PER_LAYER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let expert_bytes = (512 * n_embd / 256) * 144;
    // Versus Qwen4 expert pack (P3-8): when RUSTY_EXPERT_PACK_DIR points at a
    // pack directory, routed experts stream from the verified Q4_K pack
    // (manifest-LNN + per-record sha256) instead of GGUF ranges. The GGUF
    // range read stays the fail-open fallback.
    let pack_source: RefCell<Option<rusty_engine::qwen4_pack::Qwen4PackSource>> =
        RefCell::new(std::env::var("RUSTY_EXPERT_PACK_DIR").ok().map(|dir| {
            rusty_engine::qwen4_pack::Qwen4PackSource::new(
                dir,
                rusty_engine::moe_expert_loader::ExpertGeometry {
                    d_model: n_embd as u64,
                    ffn: (expert_bytes as u64 * 256 / 144) / n_embd as u64,
                },
            )
        }));
    // (last-use tick, use count, gate, up, down) weight bytes for one expert.
    type ExpertEntry = (u64, u32, Vec<u8>, Vec<u8>, Vec<u8>);
    let mut expert_cache: HashMap<(usize, usize), ExpertEntry> = HashMap::new();
    let mut expert_cache_hits = 0usize;
    let mut expert_cache_misses = 0usize;
    let mut expert_cache_tick = 0u64;
    // ES-7 bounded experiment: after the prompt pass, reseed the cache from the
    // prompt routing histogram (KTransformers-style placement) and pin the seeds
    // through generation. Off by default; needs RUSTY_EXPERT_CACHE_PER_LAYER.
    let seed_experts = std::env::var_os("RUSTY_EXPERT_SEED").is_some();
    let route_hist: RefCell<Vec<Vec<u64>>> = RefCell::new(vec![vec![0u64; 256]; layers]);
    let pinned: RefCell<std::collections::HashSet<(usize, usize)>> =
        RefCell::new(std::collections::HashSet::new());
    // ES-3-b: overlap routed-expert reads with compute. One reader thread streams
    // the layer's experts in the order the top-k loop consumes them, so expert
    // j+1 is read while expert j's matvecs run. Off by default (RUSTY_PREFETCH=1);
    // GGUF-range path with the expert cache off (the pack source and the cache
    // bookkeeping stay owned by the main thread). No numerics change: the same
    // bytes go through the same kernels.
    use std::sync::{Arc, Condvar, Mutex};
    type PfKey = (usize, usize);
    type PfTriple = (Vec<u8>, Vec<u8>, Vec<u8>);
    struct PfShared {
        queue: Mutex<std::collections::VecDeque<PfKey>>,
        ready: Mutex<HashMap<PfKey, PfTriple>>,
        cv: Condvar,
        done: std::sync::atomic::AtomicBool,
    }
    let prefetch_on = std::env::var_os("RUSTY_PREFETCH").is_some()
        && std::env::var_os("RUSTY_EXPERT_PACK_DIR").is_none()
        && expert_cache_k == 0;
    let pf = Arc::new(PfShared {
        queue: Mutex::new(std::collections::VecDeque::new()),
        ready: Mutex::new(HashMap::new()),
        cv: Condvar::new(),
        done: std::sync::atomic::AtomicBool::new(false),
    });
    let pf_reader = if prefetch_on {
        let pf = Arc::clone(&pf);
        let model_path = std::path::PathBuf::from(path);
        let header = f.clone();
        Some(std::thread::spawn(move || -> (u64, std::time::Duration) {
            let mut readers: HashMap<String, (std::fs::File, usize)> = HashMap::new();
            let mut bytes = 0u64;
            let mut dur = std::time::Duration::ZERO;
            loop {
                let req = {
                    let mut q = pf.queue.lock().unwrap();
                    loop {
                        if let Some(r) = q.pop_front() {
                            break Some(r);
                        }
                        if pf.done.load(std::sync::atomic::Ordering::SeqCst) {
                            break None;
                        }
                        q = pf.cv.wait(q).unwrap();
                    }
                };
                let Some((layer, e)) = req else { break };
                let names = [
                    tn_ffn_gate_exps(layer),
                    tn_ffn_up_exps(layer),
                    tn_ffn_down_exps(layer),
                ];
                let mut triple: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for (slot, name) in names.into_iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    if !readers.contains_key(name.as_str()) {
                        let (file, start) = rusty_engine::gguf::open_split_tensor(
                            &model_path,
                            &header,
                            name.as_str(),
                        )
                        .unwrap();
                        readers.insert(name.clone(), (file, start));
                    }
                    let (file, start) = readers.get_mut(name.as_str()).unwrap();
                    file.seek(SeekFrom::Start((*start + e * expert_bytes) as u64))
                        .unwrap();
                    let mut buf = vec![0u8; expert_bytes];
                    file.read_exact(&mut buf).unwrap();
                    bytes += expert_bytes as u64;
                    dur += t0.elapsed();
                    triple[slot] = buf;
                }
                let [g, u, d] = triple;
                pf.ready.lock().unwrap().insert((layer, e), (g, u, d));
                pf.cv.notify_all();
            }
            (bytes, dur)
        }))
    } else {
        None
    };
    // Experts requested from the reader but not yet consumed by the top-k loop.
    let pf_pending: RefCell<std::collections::HashSet<PfKey>> =
        RefCell::new(std::collections::HashSet::new());
    let pf_enqueue = |layer: usize, experts: &[usize]| {
        if !prefetch_on {
            return;
        }
        let mut q = pf.queue.lock().unwrap();
        let mut pending = pf_pending.borrow_mut();
        for &e in experts {
            if pending.insert((layer, e)) {
                q.push_back((layer, e));
            }
        }
        pf.cv.notify_all();
    };
    let pf_take = |key: PfKey| -> Option<PfTriple> {
        if !pf_pending.borrow_mut().remove(&key) {
            return None;
        }
        let mut ready = pf.ready.lock().unwrap();
        loop {
            if let Some(v) = ready.remove(&key) {
                return Some(v);
            }
            ready = pf.cv.wait(ready).unwrap();
        }
    };
    // RefCell so the ES-7 seed pass can borrow it between step_layer calls.
    let expert_triple = RefCell::new(
        |layer: usize, e: usize, names: [&str; 3]| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            expert_cache_tick += 1;
            let key = (layer, e);
            if let Some((stamp, count, g, u, d)) = expert_cache.get_mut(&key) {
                *stamp = expert_cache_tick;
                *count += 1;
                expert_cache_hits += 1;
                return (g.clone(), u.clone(), d.clone());
            }
            expert_cache_misses += 1;
            let prefetched = pf_take((layer, e));
            let off = e * expert_bytes;
            let packed = match pack_source.borrow_mut().as_mut() {
                Some(src) => {
                    let t0 = std::time::Instant::now();
                    match src.expert(layer, e) {
                        Ok(triple) => {
                            let mut st = io_stats.borrow_mut();
                            st.0 += (triple.0.len() + triple.1.len() + triple.2.len()) as u64;
                            st.1 += t0.elapsed();
                            Some(triple)
                        }
                        Err(err) => {
                            eprintln!(
                                "expert pack L{layer} E{e}: {err}; falling back to GGUF ranges"
                            );
                            None
                        }
                    }
                }
                None => None,
            };
            let (g, u, d) = match (prefetched, packed) {
                (Some(triple), _) => triple,
                (None, Some(triple)) => triple,
                (None, None) => (
                    read_range(names[0], off, expert_bytes),
                    read_range(names[1], off, expert_bytes),
                    read_range(names[2], off, expert_bytes),
                ),
            };
            if expert_cache_k > 0 {
                loop {
                    let n_layer = expert_cache.keys().filter(|(l, _)| *l == layer).count();
                    if n_layer < expert_cache_k {
                        break;
                    }
                    // LFU first (a frequently routed expert stays), LRU on ties.
                    let victim = expert_cache
                        .iter()
                        .filter(|((l, _), _)| *l == layer)
                        .filter(|(k, _)| !pinned.borrow().contains(k))
                        .min_by(|a, b| {
                            let (_, (sa, ca, _, _, _)) = a;
                            let (_, (sb, cb, _, _, _)) = b;
                            ca.cmp(cb).then(sa.cmp(sb))
                        })
                        .map(|(k, _)| *k);
                    match victim {
                        Some(v) => {
                            expert_cache.remove(&v);
                        }
                        None => break,
                    }
                }
                expert_cache.insert(key, (expert_cache_tick, 1, g.clone(), u.clone(), d.clone()));
            }
            (g, u, d)
        },
    );

    let mut generated: Vec<u32> = Vec::new();
    let total = ids.len() + max_new;
    let mut all_ids = ids.clone();
    // Optional per-layer input dump for oracle bisection: layout [token][layer][n_embd],
    // the mean over the 4 hyper-connection streams at the top of each layer.
    let dump_path = std::env::var_os("RUSTY_DUMP_LAYER_INP");
    let mut layer_inp_dump: Vec<f32> = Vec::new();
    // Optional per-op dumps for oracle bisection: {pos}_l{layer}_{name}.bin as LE f32.
    let cb_dir = std::env::var_os("RUSTY_CB_DIR");
    let cb_dump = |pos: usize, layer: usize, name: &str, data: &[f32]| {
        if layer != 0 && layer != 1 && layer != 3 {
            return;
        }
        if let Some(d) = &cb_dir {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(
                std::path::Path::new(d).join(format!("{pos}_l{layer}_{name}.bin")),
                bytes,
            )
            .unwrap();
        }
    };

    // ES-3-c: opt-in SSD prompt-state reuse (RUSTY_QWEN4_STATE_DIR). A hit restores
    // the carried decoder state and skips the prompt pass; a miss/foreign file falls
    // back to a full prefill and is stored afterwards. The save runs through a
    // one-shot hook inside step_layer because that closure owns the mutable state
    // for its whole lifetime.
    let state_cache = rusty_engine::qwen4_state::Qwen4StateCache::open_default();
    let state_key = state_cache
        .as_ref()
        .map(|_| rusty_engine::qwen4_state::prompt_state_key(&ids, path, layers, n_embd));
    let mut prompt_done = false;
    let mut restored_residual: Option<Vec<f32>> = None;
    if let (Some(cache), Some(key)) = (state_cache.as_ref(), state_key) {
        if let Some(st) = cache.load(key) {
            if st.matches(layers, n_embd, ids.len()) {
                gdn_state = st.gdn_state;
                conv_state = st.conv_state;
                kv_k = st.kv_k;
                kv_v = st.kv_v;
                idx_k_raw = st.idx_k_raw;
                idx_pooled = st.idx_pooled;
                ple_hist = st.ple_hist;
                restored_residual = Some(st.residual);
                prompt_done = true;
                eprintln!("state cache: hit for {} prompt tokens", ids.len());
            }
        }
    }
    // Armed only after the prompt pass (the hook must not fire mid-prefill).
    let save_after_prompt: RefCell<Option<(&rusty_engine::qwen4_state::Qwen4StateCache, u64)>> =
        RefCell::new(None);

    // Batched-prompt precompute (ES-1): dense stateless projections hoisted out of
    // the per-token loop when RUSTY_BATCH_PREFILL is set. GDN conv/state, KV append,
    // QSA pooling and the MoE routing stay token-ordered inside step_layer.
    #[derive(Clone)]
    enum AttnProj {
        Recurrent {
            qkv_out: Vec<f32>,
        },
        FullAttn {
            q_full: Vec<f32>,
            k_cur: Vec<f32>,
            v_cur: Vec<f32>,
            idx_k_raw: Vec<f32>,
            idx_q_all: Vec<f32>,
        },
    }
    struct Precomputed {
        hc_mixed: Vec<f32>,
        hc_inject: Vec<f32>,
        proj: AttnProj,
    }

    let mut step_layer = |mut residual: Vec<f32>,
                          layer: usize,
                          pos: usize,
                          token_id: usize,
                          all_ids: &[u32],
                          pre: Option<&Precomputed>|
     -> Vec<f32> {
        let save_pending = save_after_prompt.borrow_mut().take();
        if let Some((cache, key)) = save_pending {
            let view = rusty_engine::qwen4_state::Qwen4StateView {
                prompt_len: ids.len(),
                layers,
                n_embd,
                residual: residual.as_slice(),
                gdn_state: &gdn_state,
                conv_state: &conv_state,
                kv_k: &kv_k,
                kv_v: &kv_v,
                idx_k_raw: &idx_k_raw,
                idx_pooled: &idx_pooled,
                ple_hist: &ple_hist,
            };
            match cache.store(key, &view) {
                Ok(()) => eprintln!("state cache: stored for {} prompt tokens", ids.len()),
                Err(e) => eprintln!("state cache: store failed: {e}"),
            }
            return residual;
        }
        if dump_path.is_some() && pos < ids.len() {
            for i in 0..n_embd {
                let mut acc = 0.0f32;
                for c in 0..4 {
                    acc += residual[c * n_embd + i];
                }
                layer_inp_dump.push(acc * 0.25);
            }
        }
        // PLE runs before the layer's first HC mix (llama.cpp qwen4exp graph order).
        if let Some((pl, key_w, value_w, nk, nq, nc, cw)) = &ple_static {
            if layer == *pl {
                let prev: Vec<u32> = all_ids[..pos].iter().rev().copied().collect();
                let rows = rusty_engine::qwen4exp::ple_ngram_rows(
                    token_id as u32,
                    &prev,
                    cfg.ple_ngram_size,
                    cfg.ple_eos_token_id.unwrap_or(u32::MAX),
                    &cfg.ple_layer_multipliers,
                    &cfg.ple_head_offsets,
                    &cfg.ple_head_vocab_sizes,
                    cfg.ple_heads_per_ngram,
                );
                let mut ple_emb = vec![0.0f32; ple_head_dim * ple_n_heads];
                for h in 0..ple_n_heads {
                    let row = rows[h] as usize;
                    let raw = read_range(
                        "per_layer_token_embd.weight",
                        row * ple_row_bytes,
                        ple_row_bytes,
                    );
                    let vals = rusty_engine::quant::dequant_iq4_nl(&raw);
                    ple_emb[h * ple_head_dim..(h + 1) * ple_head_dim]
                        .copy_from_slice(&vals[..ple_head_dim]);
                }
                if let Some(s) = ple_scale.or(cfg.ple_token_embd_scale) {
                    for v in ple_emb.iter_mut() {
                        *v *= s;
                    }
                }
                cb_dump(pos, layer, "ple_embd", &ple_emb);
                let (new_res, normalized) = rusty_engine::qwen4exp::ple_block_1tok(
                    &ple_emb,
                    &residual,
                    key_w,
                    value_w,
                    nk,
                    nq,
                    nc,
                    cw,
                    &ple_hist,
                    n_embd,
                    4,
                    cfg.ple_conv_kernel,
                    cfg.ple_ngram_size.max(1),
                    cfg.rms_eps,
                );
                residual = new_res;
                ple_hist.insert(0, normalized);
                ple_hist.truncate(ple_hist_len);
            }
        }
        let kind = layer_kind(layer);
        let (mixed, inject) = match pre {
            Some(p) => (p.hc_mixed.clone(), p.hc_inject.clone()),
            None => {
                let hc_norm = read_f32(&tn_hc_attn_norm(layer));
                let hc_down = read_bytes(&tn_hc_attn_down_inject(layer));
                let hc_up = read_bytes(&tn_hc_attn_up(layer));
                rusty_engine::qwen4exp::hc_mix_1tok(
                    &residual, &hc_norm, &hc_down, &hc_up, n_embd, 4, 256,
                )
            }
        };
        cb_dump(pos, layer, "hc_mixed_attn", &mixed);
        cb_dump(pos, layer, "hc_inject_attn", &inject);

        let attn_linear = match kind {
            Qwen4ExpLayerKind::Recurrent => {
                let qkv_out = match pre.map(|p| &p.proj) {
                    Some(AttnProj::Recurrent { qkv_out }) => qkv_out.clone(),
                    _ => {
                        let qkv_bytes = read_bytes(&tn_attn_qkv_gate(layer));
                        rusty_engine::kernel::matvec_q8_0_dispatch(
                            &qkv_bytes, 12288, n_embd, &mixed,
                        )
                    }
                };
                let (qkv_mixed, z) = rusty_engine::qwen4exp::split_qkvz(&qkv_out, 8192, 4096, 1);
                cb_dump(pos, layer, "linear_attn_qkvz", &qkv_out);
                cb_dump(pos, layer, "linear_attn_qkv_mixed", &qkv_mixed);
                cb_dump(pos, layer, "z", &z);
                let (_q, _k, _vv) =
                    rusty_engine::qwen4exp::split_qkv(&qkv_mixed, 2048, 2048, 4096, 1);
                let conv_w = read_f32(&tn_ssm_conv1d(layer));
                let mut conv_raw = vec![0.0f32; 8192];
                let mut conv_silu = vec![0.0f32; 8192];
                for ch in 0..8192 {
                    let mut acc = 0.0f32;
                    for kpos in 0..4 {
                        let w = conv_w[kpos + ch * 4];
                        let inp = if kpos < 3 {
                            conv_state[layer][ch * 3 + kpos]
                        } else {
                            qkv_mixed[ch]
                        };
                        acc += w * inp;
                    }
                    conv_raw[ch] = acc;
                    conv_silu[ch] = acc / (1.0 + (-acc).exp());
                }
                cb_dump(pos, layer, "conv_output_raw", &conv_raw);
                cb_dump(pos, layer, "conv_output_silu", &conv_silu);
                // update conv state
                for ch in 0..8192 {
                    conv_state[layer][ch * 3] = conv_state[layer][ch * 3 + 1];
                    conv_state[layer][ch * 3 + 1] = conv_state[layer][ch * 3 + 2];
                    conv_state[layer][ch * 3 + 2] = qkv_mixed[ch];
                }
                let (cq, rest) = conv_silu.split_at(2048);
                let (ck, cv) = rest.split_at(2048);
                cb_dump(pos, layer, "q_conv", cq);
                cb_dump(pos, layer, "k_conv", ck);
                cb_dump(pos, layer, "v_conv", cv);
                let cq_n = rusty_engine::qwen4exp::gdn_l2_norm(cq, 1e-6, 128);
                let ck_n = rusty_engine::qwen4exp::gdn_l2_norm(ck, 1e-6, 128);
                cb_dump(pos, layer, "q_conv_predelta", &cq_n);
                cb_dump(pos, layer, "k_conv_predelta", &ck_n);
                cb_dump(pos, layer, "v_conv_predelta", cv);
                let beta_alpha = read_bytes(&tn_ssm_beta_alpha(layer));
                let mut ba = vec![0.0f32; 64];
                for (row, slot) in ba.iter_mut().enumerate().take(64) {
                    let mut acc = 0.0f32;
                    let base = row * n_embd * 2;
                    for (col, &mv) in mixed.iter().take(n_embd).enumerate() {
                        let bits = u16::from_le_bytes([
                            beta_alpha[base + col * 2],
                            beta_alpha[base + col * 2 + 1],
                        ]);
                        acc += f32::from_bits((bits as u32) << 16) * mv;
                    }
                    *slot = acc;
                }
                let dt_bias = read_f32(&tn_ssm_dt_bias(layer));
                let ssm_a = read_f32(&tn_ssm_a(layer));
                let (beta_v, gate_v) = rusty_engine::qwen4exp::compute_beta_gate(
                    &ba[..32],
                    &ba[32..],
                    &dt_bias,
                    &ssm_a,
                );
                cb_dump(pos, layer, "beta_alpha", &ba);
                cb_dump(pos, layer, "beta", &ba[..32]);
                cb_dump(pos, layer, "beta_sigmoid", &beta_v);
                cb_dump(pos, layer, "alpha", &ba[32..]);
                let a_softplus: Vec<f32> = ba[32..]
                    .iter()
                    .zip(&dt_bias)
                    .map(|(&a, &dt)| rusty_engine::qwen4exp::softplus(a + dt))
                    .collect();
                cb_dump(pos, layer, "a_softplus", &a_softplus);
                cb_dump(pos, layer, "gate", &gate_v);
                cb_dump(pos, layer, "state_predelta", &gdn_state[layer]);
                let (gdn_out, new_state) = rusty_engine::qwen4exp::gated_delta_net_1tok(
                    &cq_n,
                    &ck_n,
                    cv,
                    &gate_v,
                    &beta_v,
                    &gdn_state[layer],
                    128,
                    16,
                    32,
                );
                gdn_state[layer] = new_state;
                cb_dump(pos, layer, "attn_output", &gdn_out);
                let ssm_norm_w = read_f32(&tn_ssm_norm(layer));
                let mut norm_out = vec![0.0f32; 4096];
                for h in 0..32 {
                    let off = h * 128;
                    let mut ss = 0.0f32;
                    for i in 0..128 {
                        let v = gdn_out[off + i];
                        ss += v * v;
                    }
                    let inv = 1.0 / ((ss / 128.0) + 1e-6).sqrt();
                    for i in 0..128 {
                        norm_out[off + i] = gdn_out[off + i] * inv;
                    }
                }
                cb_dump(pos, layer, "norm", &norm_out);
                let mut gated = vec![0.0f32; 4096];
                for h in 0..32 {
                    let off = h * 128;
                    for i in 0..128 {
                        let zn = 1.0 / (1.0 + (-z[off + i]).exp());
                        gated[off + i] = norm_out[off + i] * ssm_norm_w[i] * zn;
                    }
                }
                cb_dump(pos, layer, "final_output", &gated);
                let ssm_out = read_bytes(&tn_ssm_out(layer));
                let out =
                    rusty_engine::kernel::matvec_q8_0_dispatch(&ssm_out, n_embd, 4096, &gated);
                cb_dump(pos, layer, "linear_attn_out", &out);
                out
            }
            Qwen4ExpLayerKind::FullAttn => {
                let o_w = read_bytes(&tn_attn_output(layer));
                let (q_full, k_cur, v_cur) = match pre.map(|p| &p.proj) {
                    Some(AttnProj::FullAttn {
                        q_full,
                        k_cur,
                        v_cur,
                        ..
                    }) => (q_full.clone(), k_cur.clone(), v_cur.clone()),
                    _ => {
                        let q_w = read_bytes(&tn_attn_q(layer));
                        let k_w = read_bytes(&tn_attn_k(layer));
                        let v_w = read_bytes(&tn_attn_v(layer));
                        (
                            rusty_engine::kernel::matvec_q8_0_dispatch(&q_w, 8192, n_embd, &mixed),
                            rusty_engine::kernel::matvec_q8_0_dispatch(&k_w, 512, n_embd, &mixed),
                            rusty_engine::kernel::matvec_q8_0_dispatch(&v_w, 512, n_embd, &mixed),
                        )
                    }
                };
                let qn_w = read_f32(&tn_attn_q_norm(layer));
                let kn_w = read_f32(&tn_attn_k_norm(layer));
                // norm k + RoPE
                let mut k_normed = vec![0.0f32; 512];
                let mut k_pre = vec![0.0f32; 512];
                for h in 0..2 {
                    let base = h * 256;
                    let mut ss = 0.0f32;
                    for i in 0..256 {
                        let v = k_cur[base + i];
                        ss += v * v;
                    }
                    let inv = 1.0 / ((ss / 256.0) + 1e-6).sqrt();
                    for i in 0..256 {
                        k_normed[base + i] = k_cur[base + i] * inv * kn_w[i];
                    }
                    k_pre[base..base + 256].copy_from_slice(&k_normed[base..base + 256]);
                    rusty_engine::qwen4exp::rope_neox_inplace(
                        &mut k_normed[base..base + 256],
                        64,
                        pos,
                        10_000_000.0,
                        Some(&[11, 11, 10, 0]),
                    );
                }
                cb_dump(pos, layer, "Kcur_raw", &k_cur);
                cb_dump(pos, layer, "Kcur_normed", &k_pre);
                cb_dump(pos, layer, "Kcur", &k_normed);
                cb_dump(pos, layer, "Vcur", &v_cur);
                kv_k[layer].push(k_normed);
                kv_v[layer].push(v_cur.clone());

                // QSA indexer: pool raw indexer keys per 4-cell block (norm + RoPE at
                // the block's first member), score with the rotated query, keep the
                // top blocks. Short contexts select every block, so the mask is
                // all-ones and attention is unchanged.
                let idx_dim = 128usize;
                let idx_k_norm = read_f32(&tn_indexer_k_norm(layer));
                let idx_q_norm = read_f32(&tn_indexer_q_norm(layer));
                let k_raw = match pre.map(|p| &p.proj) {
                    Some(AttnProj::FullAttn { idx_k_raw, .. }) => idx_k_raw.clone(),
                    _ => rusty_engine::qwen4exp::matvec_auto(
                        &read_bytes(&tn_indexer_k_proj(layer)),
                        idx_dim,
                        n_embd,
                        &mixed,
                    ),
                };
                idx_k_raw[layer].push(k_raw.clone());
                let n_cells = idx_k_raw[layer].len();
                if n_cells % 4 == 0 {
                    let block = n_cells / 4 - 1;
                    let mut pooled = vec![0.0f32; idx_dim];
                    for m in 0..4 {
                        for i in 0..idx_dim {
                            pooled[i] += idx_k_raw[layer][block * 4 + m][i];
                        }
                    }
                    for v in pooled.iter_mut() {
                        *v *= 0.25;
                    }
                    let ss: f32 = pooled.iter().map(|v| v * v).sum();
                    let inv = 1.0 / ((ss / idx_dim as f32) + 1e-6).sqrt();
                    for (v, w) in pooled.iter_mut().zip(&idx_k_norm) {
                        *v *= inv * w;
                    }
                    rusty_engine::qwen4exp::rope_neox_inplace(
                        &mut pooled,
                        64,
                        block * 4,
                        10_000_000.0,
                        Some(&[11, 11, 10, 0]),
                    );
                    idx_pooled[layer].push(pooled);
                }
                let q_all = match pre.map(|p| &p.proj) {
                    Some(AttnProj::FullAttn { idx_q_all, .. }) => idx_q_all.clone(),
                    _ => rusty_engine::qwen4exp::matvec_auto(
                        &read_bytes(&tn_indexer_q_proj(layer)),
                        4 * idx_dim,
                        n_embd,
                        &mixed,
                    ),
                };
                let mut idx_q = vec![0.0f32; 4 * idx_dim];
                for h in 0..4 {
                    let base = h * idx_dim;
                    let mut ss = 0.0f32;
                    for i in 0..idx_dim {
                        ss += q_all[base + i] * q_all[base + i];
                    }
                    let inv = 1.0 / ((ss / idx_dim as f32) + 1e-6).sqrt();
                    for i in 0..idx_dim {
                        idx_q[base + i] = q_all[base + i] * inv * idx_q_norm[i];
                    }
                    rusty_engine::qwen4exp::rope_neox_inplace(
                        &mut idx_q[base..base + idx_dim],
                        64,
                        pos,
                        10_000_000.0,
                        Some(&[11, 11, 10, 0]),
                    );
                }
                cb_dump(pos, layer, "indexer_q", &idx_q);
                cb_dump(pos, layer, "indexer_k_raw", &k_raw);
                let n_visible = idx_pooled[layer].len();
                let mut idx_scores = vec![f32::NEG_INFINITY; n_visible];
                for (p, slot) in idx_scores.iter_mut().enumerate() {
                    let mut sc = 0.0f32;
                    for h in 0..4 {
                        let mut dot = 0.0f32;
                        for i in 0..idx_dim {
                            dot += idx_q[h * idx_dim + i] * idx_pooled[layer][p][i];
                        }
                        sc += dot.max(0.0);
                    }
                    *slot = sc / (idx_dim as f32).sqrt();
                }
                cb_dump(pos, layer, "indexer_score", &idx_scores);
                let cell_mask =
                    rusty_engine::qwen4exp::qsa_cell_mask(&idx_scores, 4, 2048, n_cells);
                if std::env::var_os("RUSTY_QSA_STATS").is_some() {
                    let mut st = qsa_stats.borrow_mut();
                    st.0 += cell_mask.iter().filter(|b| **b).count() as u64;
                    st.1 += n_cells as u64;
                }
                // Row list: iterate the visible cells only, never rescan the mask.
                let selected = rusty_engine::qwen4exp::visible_cells(&cell_mask);

                let mut attn_out = vec![0.0f32; 4096];
                let mut q_normed_all = vec![0.0f32; 4096];
                let mut q_roped_all = vec![0.0f32; 4096];
                let mut gate_sig_all = vec![0.0f32; 4096];
                let mut pregate = vec![0.0f32; 4096];
                for h in 0..16usize {
                    let base = h * 512;
                    let mut qh = [0.0f32; 256];
                    let mut ss = 0.0f32;
                    for i in 0..256 {
                        let v = q_full[base + i];
                        ss += v * v;
                    }
                    let inv = 1.0 / ((ss / 256.0) + 1e-6).sqrt();
                    for i in 0..256 {
                        qh[i] = q_full[base + i] * inv * qn_w[i];
                        q_normed_all[h * 256 + i] = qh[i];
                    }
                    rusty_engine::qwen4exp::rope_neox_inplace(
                        &mut qh,
                        64,
                        pos,
                        10_000_000.0,
                        Some(&[11, 11, 10, 0]),
                    );
                    q_roped_all[h * 256..(h + 1) * 256].copy_from_slice(&qh);
                    let mut gate = [0.0f32; 256];
                    for i in 0..256 {
                        gate[i] = 1.0 / (1.0 + (-q_full[base + 256 + i]).exp());
                        gate_sig_all[h * 256 + i] = gate[i];
                    }
                    let kv = h / 8;
                    // attention over the QSA-selected cells (row list, not a full scan)
                    let mut scores = Vec::with_capacity(selected.len());
                    for &tpos in &selected {
                        let entry = &kv_k[layer][tpos];
                        let kk = &entry[kv * 256..(kv + 1) * 256];
                        let mut dot = 0.0f32;
                        for i in 0..256 {
                            dot += qh[i] * kk[i];
                        }
                        scores.push(dot / (256.0f32).sqrt());
                    }
                    let maxs = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut exps: Vec<f32> = scores.iter().map(|s| (s - maxs).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for e in exps.iter_mut() {
                        *e /= sum;
                    }
                    let out_base = h * 256;
                    for (j, &tpos) in selected.iter().enumerate() {
                        let e = exps[j];
                        let vrow = &kv_v[layer][tpos];
                        for i in 0..256 {
                            pregate[out_base + i] += e * vrow[kv * 256 + i];
                        }
                    }
                    for i in 0..256 {
                        attn_out[out_base + i] = pregate[out_base + i] * gate[i];
                    }
                }
                cb_dump(pos, layer, "Qcur_full", &q_full);
                cb_dump(pos, layer, "Qcur_normed", &q_normed_all);
                cb_dump(pos, layer, "Qcur", &q_roped_all);
                cb_dump(pos, layer, "gate_sigmoid", &gate_sig_all);
                cb_dump(pos, layer, "attn_pregate", &pregate);
                cb_dump(pos, layer, "attn_gated", &attn_out);
                let o = rusty_engine::kernel::matvec_q8_0_dispatch(&o_w, n_embd, 4096, &attn_out);
                cb_dump(pos, layer, "attn_output", &o);
                o
            }
        };
        residual =
            rusty_engine::qwen4exp::hc_combine(&residual, &attn_linear, &inject, n_embd, 4, 1);

        // FFN
        let hc_norm_f = read_f32(&tn_hc_ffn_norm(layer));
        let hc_down_f = read_bytes(&tn_hc_ffn_down_inject(layer));
        let hc_up_f = read_bytes(&tn_hc_ffn_up(layer));
        let (mixed_f, inject_f) = rusty_engine::qwen4exp::hc_mix_1tok(
            &residual, &hc_norm_f, &hc_down_f, &hc_up_f, n_embd, 4, 256,
        );
        cb_dump(pos, layer, "hc_mixed_ffn", &mixed_f);
        cb_dump(pos, layer, "hc_inject_ffn", &inject_f);
        let gate_w = read_bytes(&tn_ffn_gate_shexp(layer));
        let up_w = read_bytes(&tn_ffn_up_shexp(layer));
        let down_w = read_bytes(&tn_ffn_down_shexp(layer));
        let gv = rusty_engine::kernel::matvec_q8_0_dispatch(&gate_w, 512, n_embd, &mixed_f);
        let uv = rusty_engine::kernel::matvec_q8_0_dispatch(&up_w, 512, n_embd, &mixed_f);
        let mut hidden = vec![0.0f32; 512];
        for i in 0..512 {
            let silu = gv[i] / (1.0 + (-gv[i]).exp());
            hidden[i] = silu * uv[i];
        }
        cb_dump(pos, layer, "ffn_gate", &gv);
        cb_dump(pos, layer, "ffn_up", &uv);
        cb_dump(pos, layer, "ffn_swiglu", &hidden);
        let shexp_out = rusty_engine::kernel::matvec_q8_0_dispatch(&down_w, n_embd, 512, &hidden);
        cb_dump(pos, layer, "ffn_shexp", &shexp_out);
        let gate_inp = read_f32(&tn_ffn_gate_inp(layer));
        let mut rlogits = vec![0.0f32; 256];
        for (row, slot) in rlogits.iter_mut().enumerate().take(256) {
            let mut acc = 0.0f32;
            let base = row * n_embd;
            for (col, &mv) in mixed_f.iter().take(n_embd).enumerate() {
                acc += gate_inp[base + col] * mv;
            }
            *slot = acc;
        }
        cb_dump(pos, layer, "ffn_moe_logits", &rlogits);
        let mut idxs: Vec<usize> = (0..256).collect();
        idxs.sort_by(|&a, &b| rlogits[b].partial_cmp(&rlogits[a]).unwrap());
        let topk = &idxs[..8];
        let maxlgt = topk
            .iter()
            .map(|&i| rlogits[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut wts = [0.0f32; 8];
        let mut sum = 0.0f32;
        for (j, &i) in topk.iter().enumerate() {
            wts[j] = (rlogits[i] - maxlgt).exp();
            sum += wts[j];
        }
        for w in wts.iter_mut() {
            *w /= sum;
        }
        cb_dump(pos, layer, "ffn_moe_weights_norm", &wts);
        if prefetch_on {
            pf_enqueue(layer, topk);
        }
        if seed_experts && pos < ids.len() {
            let mut hist = route_hist.borrow_mut();
            for &e in topk.iter() {
                hist[layer][e] += 1;
            }
        }
        if std::env::var_os("RUSTY_ROUTE_LOG").is_some() {
            eprintln!("route pos={pos} layer={layer} topk={:?}", topk);
        }
        let mut moe_out = vec![0.0f32; n_embd];
        for (j, &e) in topk.iter().enumerate() {
            let (g0, u0, d0) = (expert_triple.borrow_mut())(
                layer,
                e,
                [
                    tn_ffn_gate_exps(layer).as_str(),
                    tn_ffn_up_exps(layer).as_str(),
                    tn_ffn_down_exps(layer).as_str(),
                ],
            );
            let rg = rusty_engine::kernel::matvec_q4_k_dispatch(&g0, 512, n_embd, &mixed_f);
            let ru = rusty_engine::kernel::matvec_q4_k_dispatch(&u0, 512, n_embd, &mixed_f);
            let mut rh = vec![0.0f32; 512];
            for i in 0..512 {
                let silu = rg[i] / (1.0 + (-rg[i]).exp());
                rh[i] = silu * ru[i];
            }
            let rout = rusty_engine::kernel::matvec_q4_k_dispatch(&d0, n_embd, 512, &rh);
            for i in 0..n_embd {
                moe_out[i] += wts[j] * rout[i];
            }
        }
        cb_dump(pos, layer, "ffn_moe_out", &moe_out);
        let shexp_gate_w = read_f32(&tn_ffn_gate_inp_shexp(layer));
        let mut shexp_gate = 0.0f32;
        for i in 0..n_embd {
            shexp_gate += shexp_gate_w[i] * mixed_f[i];
        }
        cb_dump(pos, layer, "shared_expert_gate", &[shexp_gate]);
        shexp_gate = 1.0 / (1.0 + (-shexp_gate).exp());
        cb_dump(pos, layer, "shared_expert_gate_sigmoid", &[shexp_gate]);
        let gated_shexp: Vec<f32> = shexp_out.iter().map(|v| v * shexp_gate).collect();
        cb_dump(pos, layer, "ffn_shexp_gated", &gated_shexp);
        let mut ffn_out = moe_out;
        for i in 0..n_embd {
            ffn_out[i] += gated_shexp[i];
        }
        cb_dump(pos, layer, "ffn_out", &ffn_out);
        residual = rusty_engine::qwen4exp::hc_combine(&residual, &ffn_out, &inject_f, n_embd, 4, 1);
        residual
    };

    // Prompt pass. Layer-outer (RUSTY_BATCH_PREFILL) reads each layer's dense
    // weights once for all prompt tokens; token-outer is the reference order.
    let mut residuals: Vec<Vec<f32>> = match restored_residual {
        Some(r) => vec![r],
        None => ids
            .iter()
            .map(|&id| {
                let x = embd_row(id as usize);
                let mut r = vec![0.0f32; n_embd * 4];
                for c in 0..4 {
                    r[c * n_embd..(c + 1) * n_embd].copy_from_slice(&x);
                }
                r
            })
            .collect(),
    };
    if !prompt_done {
        if std::env::var_os("RUSTY_BATCH_PREFILL").is_some() {
            // Layer-outer with batched dense projections: for each layer every prompt
            // token's residual input is known, so the HC mix and the stateless
            // attention/indexer projections run as one matmul over all rows. The
            // token loop then only does the stateful part (GDN, KV, QSA, MoE).
            let rows = ids.len();
            let ple_layer = ple_static.as_ref().map(|(pl, ..)| *pl);
            for layer in 0..layers {
                // PLE runs before the layer's first HC mix and is stateful per token,
                // so this one layer keeps the token-ordered path.
                if Some(layer) == ple_layer {
                    for pos in 0..rows {
                        let r = std::mem::take(&mut residuals[pos]);
                        residuals[pos] =
                            step_layer(r, layer, pos, ids[pos] as usize, &all_ids, None);
                    }
                    continue;
                }
                let hc_norm = read_f32(&tn_hc_attn_norm(layer));
                let hc_down = read_bytes(&tn_hc_attn_down_inject(layer));
                let hc_up = read_bytes(&tn_hc_attn_up(layer));
                let mut res_flat = Vec::with_capacity(rows * n_embd * 4);
                for r in &residuals {
                    res_flat.extend_from_slice(r);
                }
                let (mixed_all, inject_all) = rusty_engine::qwen4exp::hc_mix_rows(
                    &res_flat, rows, &hc_norm, &hc_down, &hc_up, n_embd, 4, 256,
                );
                let projs: Vec<AttnProj> = match layer_kind(layer) {
                    Qwen4ExpLayerKind::Recurrent => {
                        let qkv_bytes = read_bytes(&tn_attn_qkv_gate(layer));
                        let out = rusty_engine::kernel::matmul_q8_0_dispatch(
                            &qkv_bytes, 12288, n_embd, &mixed_all, rows,
                        );
                        (0..rows)
                            .map(|r| AttnProj::Recurrent {
                                qkv_out: out[r * 12288..(r + 1) * 12288].to_vec(),
                            })
                            .collect()
                    }
                    Qwen4ExpLayerKind::FullAttn => {
                        let q_w = read_bytes(&tn_attn_q(layer));
                        let k_w = read_bytes(&tn_attn_k(layer));
                        let v_w = read_bytes(&tn_attn_v(layer));
                        let q_all = rusty_engine::kernel::matmul_q8_0_dispatch(
                            &q_w, 8192, n_embd, &mixed_all, rows,
                        );
                        let k_all = rusty_engine::kernel::matmul_q8_0_dispatch(
                            &k_w, 512, n_embd, &mixed_all, rows,
                        );
                        let v_all = rusty_engine::kernel::matmul_q8_0_dispatch(
                            &v_w, 512, n_embd, &mixed_all, rows,
                        );
                        let ik_w = read_bytes(&tn_indexer_k_proj(layer));
                        let iq_w = read_bytes(&tn_indexer_q_proj(layer));
                        let ik_all = rusty_engine::qwen4exp::matmul_auto(
                            &ik_w, 128, n_embd, &mixed_all, rows,
                        );
                        let iq_all = rusty_engine::qwen4exp::matmul_auto(
                            &iq_w, 512, n_embd, &mixed_all, rows,
                        );
                        (0..rows)
                            .map(|r| AttnProj::FullAttn {
                                q_full: q_all[r * 8192..(r + 1) * 8192].to_vec(),
                                k_cur: k_all[r * 512..(r + 1) * 512].to_vec(),
                                v_cur: v_all[r * 512..(r + 1) * 512].to_vec(),
                                idx_k_raw: ik_all[r * 128..(r + 1) * 128].to_vec(),
                                idx_q_all: iq_all[r * 512..(r + 1) * 512].to_vec(),
                            })
                            .collect()
                    }
                };
                for pos in 0..rows {
                    let pre = Precomputed {
                        hc_mixed: mixed_all[pos * n_embd..(pos + 1) * n_embd].to_vec(),
                        hc_inject: inject_all[pos * 4..(pos + 1) * 4].to_vec(),
                        proj: projs[pos].clone(),
                    };
                    let r = std::mem::take(&mut residuals[pos]);
                    residuals[pos] =
                        step_layer(r, layer, pos, ids[pos] as usize, &all_ids, Some(&pre));
                }
            }
        } else {
            for pos in 0..ids.len() {
                for layer in 0..layers {
                    let r = std::mem::take(&mut residuals[pos]);
                    residuals[pos] = step_layer(r, layer, pos, ids[pos] as usize, &all_ids, None);
                }
            }
        }
        if let (Some(cache), Some(key)) = (state_cache.as_ref(), state_key) {
            *save_after_prompt.borrow_mut() = Some((cache, key));
            let last = residuals.pop().unwrap();
            let last = step_layer(last, 0, 0, ids[0] as usize, &all_ids, None);
            residuals.push(last);
        }
    }

    if seed_experts {
        if expert_cache_k == 0 {
            eprintln!("expert seed: RUSTY_EXPERT_CACHE_PER_LAYER=0, nothing to seed");
        } else {
            let hist = route_hist.borrow();
            let mut seeded = 0usize;
            for layer in 0..layers {
                let mut order: Vec<usize> = (0..256).collect();
                order.sort_by(|&a, &b| hist[layer][b].cmp(&hist[layer][a]));
                for &e in order.iter().take(expert_cache_k) {
                    if hist[layer][e] == 0 {
                        continue;
                    }
                    let _ = (expert_triple.borrow_mut())(
                        layer,
                        e,
                        [
                            tn_ffn_gate_exps(layer).as_str(),
                            tn_ffn_up_exps(layer).as_str(),
                            tn_ffn_down_exps(layer).as_str(),
                        ],
                    );
                    pinned.borrow_mut().insert((layer, e));
                    seeded += 1;
                }
            }
            drop(hist);
            eprintln!(
                "expert seed: {seeded} experts preloaded from the prompt histogram (K={expert_cache_k})"
            );
        }
    }

    for (pos, _) in (0..total).enumerate() {
        let token_id = if pos < ids.len() {
            ids[pos] as usize
        } else {
            *generated.last().unwrap() as usize
        };
        // Prompt tokens are already through the stack; only their head output is
        // needed for the last one, and only that one reaches the head below.
        let residual = if pos < ids.len() {
            if pos < ids.len() - 1 {
                continue;
            }
            residuals.pop().unwrap()
        } else {
            let x = embd_row(token_id);
            let mut r = vec![0.0f32; n_embd * 4];
            for c in 0..4 {
                r[c * n_embd..(c + 1) * n_embd].copy_from_slice(&x);
            }
            for layer in 0..layers {
                r = step_layer(r, layer, pos, token_id, &all_ids, None);
            }
            r
        };
        let ohn = read_f32("output_hc_norm.weight");
        let ohd = read_bytes("output_hc_down.weight");
        let ohu = read_bytes("output_hc_up.weight");
        let hidden_out = rusty_engine::qwen4exp::hc_mix_1tok_noinject(
            &residual, &ohn, &ohd, &ohu, n_embd, 4, 256,
        );
        let out_w = read_bytes("output.weight");
        let out_t = f
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .unwrap();
        let vocab = out_t.dims[1];
        let logits = rusty_engine::kernel::matvec_q8_0_dispatch(&out_w, vocab, n_embd, &hidden_out);
        let mut top: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let next = top[0].0 as u32;
        let txt = bpe.decode(&[next]);
        if pos < ids.len() - 1 {
            eprintln!(
                "prefill pos={pos} tok={} -> next={} {:?}",
                token_id, next, txt
            );
        } else {
            let top5: Vec<String> = top
                .iter()
                .take(5)
                .map(|(id, sc)| format!("{id}:{sc:.3}"))
                .collect();
            println!(
                "gen pos={pos} next={} score={:.4} text={:?} top5=[{}]",
                next,
                top[0].1,
                txt,
                top5.join(" ")
            );
            generated.push(next);
            all_ids.push(next);
            if generated.len() >= max_new {
                break;
            }
            if Some(next) == meta.eos_token_id {
                eprintln!("eos");
                break;
            }
        }
    }
    if let Some(h) = pf_reader {
        pf.done.store(true, std::sync::atomic::Ordering::SeqCst);
        pf.cv.notify_all();
        let (pf_bytes, pf_time) = h.join().unwrap();
        let mut st = io_stats.borrow_mut();
        st.0 += pf_bytes;
        st.1 += pf_time;
    }
    if std::env::var_os("RUSTY_IO_STATS").is_some() {
        let st = io_stats.borrow();
        eprintln!("io: {} bytes read in {:?}", st.0, st.1);
        eprintln!(
            "expert cache: hits={} misses={}",
            expert_cache_hits, expert_cache_misses
        );
    }
    if std::env::var_os("RUSTY_QSA_STATS").is_some() {
        let st = qsa_stats.borrow();
        let ratio = if st.1 == 0 {
            0.0
        } else {
            st.0 as f64 / st.1 as f64
        };
        eprintln!(
            "qsa: kept {} of {} cells ({:.2}% kept, {:.2}% hidden)",
            st.0,
            st.1,
            ratio * 100.0,
            (1.0 - ratio) * 100.0
        );
    }
    if let Some(p) = dump_path {
        let mut out = Vec::with_capacity(layer_inp_dump.len() * 4);
        for v in &layer_inp_dump {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(p, out).unwrap();
        eprintln!("dumped {} layer-input floats", layer_inp_dump.len());
    }
    let full = bpe.decode(&all_ids);
    println!("FULL={:?}", full);
}

fn qwen4_smoke(path: &str) {
    use rusty_engine::qwen4exp_contract::*;
    let f = match rusty_engine::gguf::parse_file_split(std::path::Path::new(path), 32 * 1024 * 1024)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("qwen4-smoke: {e}");
            std::process::exit(1);
        }
    };
    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes =
            rusty_engine::gguf::read_tensor_bytes_split(std::path::Path::new(path), &f, name)
                .unwrap();
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let a = read_f32(&tn_ssm_a(0));
    let dt = read_f32(&tn_ssm_dt_bias(0));
    let norm = read_f32(&tn_ssm_norm(0));
    println!("ssm_a[0..4]={:?}", &a[..4.min(a.len())]);
    println!("ssm_dt_bias[0..4]={:?}", &dt[..4.min(dt.len())]);
    println!("ssm_norm[0..4]={:?}", &norm[..4.min(norm.len())]);
    let beta_raw = vec![0.0f32; a.len()];
    let alpha = vec![0.0f32; a.len()];
    let (beta, gate) = rusty_engine::qwen4exp::compute_beta_gate(&beta_raw, &alpha, &dt, &a);
    println!("beta[0..4]={:?}", &beta[..4.min(beta.len())]);
    println!("gate[0..4]={:?}", &gate[..4.min(gate.len())]);

    // Real-weight single-token embedding read (Q8_0 row slice, no full 540MB load)
    let emb = f.tensors.iter().find(|t| t.name == TN_TOKEN_EMBD).unwrap();
    let n_embd = emb.dims[0];
    let row_bytes = (n_embd / 32) * 34; // Q8_0 block
    let row0 = rusty_engine::gguf::read_tensor_bytes_split_range(
        std::path::Path::new(path),
        &f,
        TN_TOKEN_EMBD,
        0,
        row_bytes,
    )
    .unwrap();
    // dequant Q8_0 row to f32
    let mut v = vec![0.0f32; n_embd];
    for (bi, blk) in row0.chunks_exact(34).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..32 {
            v[bi * 32 + j] = (blk[2 + j] as i8 as f32) * d;
        }
    }
    let norm2 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!("token0_embd_norm={norm2} first4={:?}", &v[..4]);

    // Real matvec: qkv_gate (Q8_0 [2048,12288]) * token0_embd -> 12288
    let qkv_name = tn_attn_qkv_gate(0);
    let qkv_bytes =
        rusty_engine::gguf::read_tensor_bytes_split(std::path::Path::new(path), &f, &qkv_name)
            .unwrap();
    let qkv_out = rusty_engine::kernel::matvec_q8_0(&qkv_bytes, 12288, 2048, &v);
    let (qkv_mixed, z) = rusty_engine::qwen4exp::split_qkvz(&qkv_out, 8192, 4096, 1);
    let (q, k, vv) = rusty_engine::qwen4exp::split_qkv(&qkv_mixed, 2048, 2048, 4096, 1);
    let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    let kn = k.iter().map(|x| x * x).sum::<f32>().sqrt();
    let vn = vv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let zn = z.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!(
        "qkv_gate_out_norm={}",
        qkv_out.iter().map(|x| x * x).sum::<f32>().sqrt()
    );
    println!("q_norm={qn} k_norm={kn} v_norm={vn} z_norm={zn}");

    // SSM conv1d (F32 [4,8192]) over qkv_mixed, 1 token (history zeros)
    let conv = read_f32(&tn_ssm_conv1d(0)); // [kernel=4, channels=8192] contiguous by ne0
    let channels = 8192usize;
    let ksize = 4usize;
    let mut conv_silu = vec![0.0f32; channels];
    for ch in 0..channels {
        let mut acc = 0.0f32;
        for kpos in 0..ksize {
            let w = conv[kpos + ch * ksize];
            let inp = if kpos == ksize - 1 {
                qkv_mixed[ch]
            } else {
                0.0f32
            }; // 1-token, zero history
            acc += w * inp;
        }
        conv_silu[ch] = acc / (1.0 + (-acc).exp()); // SiLU
    }
    let cn = conv_silu.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!("conv_silu_norm={cn} (1-token zero-history approx)");
    // split conv output into q/k/v and GDN L2 norm q,k
    let (cq, ck, cv) = rusty_engine::qwen4exp::split_qkv(&conv_silu, 2048, 2048, 4096, 1);
    let cq_n = rusty_engine::qwen4exp::gdn_l2_norm(&cq, 1e-6, 128);
    let ck_n = rusty_engine::qwen4exp::gdn_l2_norm(&ck, 1e-6, 128);
    println!(
        "conv_q_norm={} conv_k_norm={} conv_v_norm={}",
        cq_n.iter().map(|x| x * x).sum::<f32>().sqrt(),
        ck_n.iter().map(|x| x * x).sum::<f32>().sqrt(),
        cv.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    // Real beta/alpha from beta_alpha (BF16 [2048,64]) * token0 embd
    let ba_bytes = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_ssm_beta_alpha(0),
    )
    .unwrap();
    let embd_vec = {
        let mut vv = vec![0.0f32; n_embd];
        for (bi, blk) in row0.chunks_exact(34).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                vv[bi * 32 + j] = (blk[2 + j] as i8 as f32) * d;
            }
        }
        vv
    };
    let mut ba_out = vec![0.0f32; 64];
    for (row, slot) in ba_out.iter_mut().enumerate().take(64) {
        let mut acc = 0.0f32;
        for (col, &mv) in embd_vec.iter().take(2048).enumerate() {
            let idx = (row * 2048 + col) * 2;
            let bits = u16::from_le_bytes([ba_bytes[idx], ba_bytes[idx + 1]]) as u32;
            let w = f32::from_bits(bits << 16); // BF16
            acc += w * mv;
        }
        *slot = acc;
    }
    let beta_raw = ba_out[..32].to_vec();
    let alpha = ba_out[32..].to_vec();
    let (beta_v, gate_v) = rusty_engine::qwen4exp::compute_beta_gate(&beta_raw, &alpha, &dt, &a);
    println!("beta_real[0..4]={:?}", &beta_v[..4]);
    println!("gate_real[0..4]={:?}", &gate_v[..4]);

    // Minimal GDN 1-token step (zero state)
    let state0 = vec![0.0f32; 128 * 128 * 32];
    let (gdn_out, _state1) = rusty_engine::qwen4exp::gated_delta_net_1tok(
        &cq_n, &ck_n, &cv, &gate_v, &beta_v, &state0, 128, 16, 32,
    );
    let gdn_norm = gdn_out.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!("gdn_out_norm={gdn_norm} first4={:?}", &gdn_out[..4]);

    // gated RMSNorm(output, ssm_norm[128], z[4096]) per head_v_dim group
    let ssm_norm_w = read_f32(&tn_ssm_norm(0));
    let mut gated = vec![0.0f32; 4096];
    for h in 0..32 {
        let off = h * 128;
        let mut ss = 0.0f32;
        for i in 0..128 {
            let x = gdn_out[off + i];
            ss += x * x;
        }
        let inv = 1.0 / ((ss / 128.0) + 1e-6f32).sqrt();
        for i in 0..128 {
            let zn = 1.0 / (1.0 + (-z[off + i]).exp()); // sigmoid(z)
            gated[off + i] = gdn_out[off + i] * inv * ssm_norm_w[i] * zn;
        }
    }
    println!(
        "gated_norm={}",
        gated.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    // ssm_out projection Q8_0 [4096,2048]
    let ssm_out_bytes =
        rusty_engine::gguf::read_tensor_bytes_split(std::path::Path::new(path), &f, &tn_ssm_out(0))
            .unwrap();
    let attn_linear = rusty_engine::kernel::matvec_q8_0(&ssm_out_bytes, 2048, 4096, &gated);
    println!(
        "attn_linear_norm={}",
        attn_linear.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    // HC residual init: hc copies of token embedding
    let mut residual = vec![0.0f32; 2048 * 4];
    for c in 0..4 {
        residual[c * 2048..(c + 1) * 2048].copy_from_slice(&embd_vec);
    }
    // HC mix with real weights (attn)
    let hc_norm = read_f32(&tn_hc_attn_norm(0));
    let hc_down = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_hc_attn_down_inject(0),
    )
    .unwrap();
    let hc_up = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_hc_attn_up(0),
    )
    .unwrap();
    let (mixed, inject) =
        rusty_engine::qwen4exp::hc_mix_1tok(&residual, &hc_norm, &hc_down, &hc_up, 2048, 4, 256);
    println!(
        "hc_mixed_norm={} inject={:?}",
        mixed.iter().map(|x| x * x).sum::<f32>().sqrt(),
        inject
    );
    let combined = rusty_engine::qwen4exp::hc_combine(&residual, &attn_linear, &inject, 2048, 4, 1);
    println!(
        "hc_combine_norm={}",
        combined.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    // Shared expert FFN (real weights, Q8_0) as smoke
    let gate_w = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_ffn_gate_shexp(0),
    )
    .unwrap();
    let up_w = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_ffn_up_shexp(0),
    )
    .unwrap();
    let down_w = rusty_engine::gguf::read_tensor_bytes_split(
        std::path::Path::new(path),
        &f,
        &tn_ffn_down_shexp(0),
    )
    .unwrap();
    let gate_v = rusty_engine::kernel::matvec_q8_0(&gate_w, 512, 2048, &embd_vec);
    let up_v = rusty_engine::kernel::matvec_q8_0(&up_w, 512, 2048, &embd_vec);
    let mut hidden = vec![0.0f32; 512];
    for i in 0..512 {
        let silu = gate_v[i] / (1.0 + (-gate_v[i]).exp());
        hidden[i] = silu * up_v[i];
    }
    let shexp_out = rusty_engine::kernel::matvec_q8_0(&down_w, 2048, 512, &hidden);
    println!(
        "shexp_out_norm={}",
        shexp_out.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    // Router top-k (real gate_inp F32 [2048,256]) + routed experts streaming
    let gate_inp = read_f32(&tn_ffn_gate_inp(0));
    // logits = gate_inp[256,2048] * embd
    let mut logits = vec![0.0f32; 256];
    for row in 0..256 {
        let mut acc = 0.0f32;
        for col in 0..2048 {
            acc += gate_inp[row * 2048 + col] * embd_vec[col];
        }
        logits[row] = acc;
    }
    let mut idxs: Vec<usize> = (0..256).collect();
    idxs.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let topk = &idxs[..8];
    let maxl = topk
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut wts = [0.0f32; 8];
    let mut sum = 0.0f32;
    for (j, &i) in topk.iter().enumerate() {
        wts[j] = (logits[i] - maxl).exp();
        sum += wts[j];
    }
    for w in wts.iter_mut() {
        *w /= sum;
    }
    println!("topk={:?} w0={:.4}", topk, wts[0]);

    let expert_bytes = (512 * 2048 / 256) * 144; // Q4_K
    let mut moe_out = vec![0.0f32; 2048];
    for (j, &e) in topk.iter().enumerate() {
        let off = e * expert_bytes;
        let g0 = rusty_engine::gguf::read_tensor_bytes_split_range(
            std::path::Path::new(path),
            &f,
            &tn_ffn_gate_exps(0),
            off,
            expert_bytes,
        )
        .unwrap();
        let u0 = rusty_engine::gguf::read_tensor_bytes_split_range(
            std::path::Path::new(path),
            &f,
            &tn_ffn_up_exps(0),
            off,
            expert_bytes,
        )
        .unwrap();
        let d0 = rusty_engine::gguf::read_tensor_bytes_split_range(
            std::path::Path::new(path),
            &f,
            &tn_ffn_down_exps(0),
            off,
            expert_bytes,
        )
        .unwrap();
        let rg = rusty_engine::kernel::matvec_q4_k_dispatch(&g0, 512, 2048, &embd_vec);
        let ru = rusty_engine::kernel::matvec_q4_k_dispatch(&u0, 512, 2048, &embd_vec);
        let mut rh = vec![0.0f32; 512];
        for i in 0..512 {
            let silu = rg[i] / (1.0 + (-rg[i]).exp());
            rh[i] = silu * ru[i];
        }
        let rout = rusty_engine::kernel::matvec_q4_k_dispatch(&d0, 2048, 512, &rh);
        for i in 0..2048 {
            moe_out[i] += wts[j] * rout[i];
        }
    }
    // combine with shared expert (simple sum for smoke)
    let mut ffn_out = moe_out.clone();
    for i in 0..2048 {
        ffn_out[i] += shexp_out[i];
    }
    println!(
        "moe_out_norm={} ffn_out_norm={}",
        moe_out.iter().map(|x| x * x).sum::<f32>().sqrt(),
        ffn_out.iter().map(|x| x * x).sum::<f32>().sqrt()
    );

    println!("qwen4_smoke_ok=true tensors_total={}", f.n_tensors);
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = 127 - 15 + 1;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3ff;
        return f32::from_bits((sign << 31) | (e << 23) | (f << 13));
    }
    if exp == 31 {
        let v = if frac == 0 {
            0x7f800000u32
        } else {
            0x7fc00000u32
        };
        return f32::from_bits((sign << 31) | v);
    }
    let e = exp + (127 - 15);
    f32::from_bits((sign << 31) | (e << 23) | (frac << 13))
}

fn qwen4_read(path: &str, name: &str) {
    let f = match rusty_engine::gguf::parse_file_split(std::path::Path::new(path), 32 * 1024 * 1024)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty qwen4-read {path}: {e}");
            std::process::exit(1);
        }
    };
    match rusty_engine::gguf::read_tensor_bytes_split(std::path::Path::new(path), &f, name) {
        Ok(bytes) => {
            let t = f.tensors.iter().find(|t| t.name == name).unwrap();
            println!(
                "{} type={:?} dims={:?} bytes={}",
                name,
                t.ggml_type,
                t.dims,
                bytes.len()
            );
        }
        Err(e) => {
            eprintln!("rusty qwen4-read {name}: {e}");
            std::process::exit(1);
        }
    }
}

fn qwen4_layer(path: &str, layer_s: &str) {
    use rusty_engine::qwen4exp_contract::{
        layer_kind, required_global_tensor_names, required_layer_tensor_names,
    };
    let layer: usize = layer_s.parse().unwrap_or_else(|_| {
        eprintln!("rusty qwen4-layer: bad layer '{layer_s}'");
        std::process::exit(2);
    });
    let f = match rusty_engine::gguf::parse_file_split(std::path::Path::new(path), 32 * 1024 * 1024)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty qwen4-layer {path}: {e}");
            std::process::exit(1);
        }
    };
    let cfg = match rusty_engine::model::ModelConfig::from_file(&f) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rusty qwen4-layer {path}: {e}");
            std::process::exit(1);
        }
    };
    if !cfg.is_qwen4exp() {
        eprintln!("not qwen4exp: {}", cfg.arch);
        std::process::exit(2);
    }
    let kind = layer_kind(layer);
    println!("layer={layer} kind={:?}", kind);
    if std::env::var_os("RUSTY_PLE_RAW").is_some() {
        for t in &f.tensors {
            if t.name.contains("per_layer")
                || t.name.contains("indexer")
                || t.name.ends_with(".scale")
            {
                println!("TEN {} type={:?} dims={:?}", t.name, t.ggml_type, t.dims);
            }
        }
        if f.tensors
            .iter()
            .any(|t| t.name == "per_layer_token_embd.scale")
        {
            let b = rusty_engine::gguf::read_tensor_bytes_split(
                std::path::Path::new(path),
                &f,
                "per_layer_token_embd.scale",
            )
            .unwrap();
            let vals: Vec<f32> = b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            println!("RAW per_layer_token_embd.scale = {:?}", vals);
        }
        for (k, v) in &f.metadata {
            if k.contains("ple")
                || k.contains("per_layer")
                || k.contains("indexer")
                || k.contains("compress")
            {
                println!("RAW {k} = {:?}", v);
            }
        }
    }
    println!(
        "ple layer={} ngram_size={} heads_per_ngram={} conv_kernel={} head_dim={} n_heads={} embd_per_layer={} multipliers={:?} head_offsets={:?} head_vocab_sizes={:?} eos={:?} image={:?} scale={:?}",
        cfg.ple_layer.unwrap_or(usize::MAX),
        cfg.ple_ngram_size,
        cfg.ple_heads_per_ngram,
        cfg.ple_conv_kernel,
        cfg.ple_n_embd_per_layer,
        cfg.ple_head_count(),
        cfg.ple_n_embd_per_layer,
        cfg.ple_layer_multipliers,
        cfg.ple_head_offsets,
        cfg.ple_head_vocab_sizes,
        cfg.ple_eos_token_id,
        cfg.ple_image_token_id,
        cfg.ple_token_embd_scale,
    );
    let mut total: u64 = 0;
    let mut show = required_global_tensor_names();
    show.extend(required_layer_tensor_names(layer, kind));
    for name in show {
        if let Some(t) = f.tensors.iter().find(|t| t.name == name) {
            let nbytes = t.nbytes().unwrap_or(0) as u64;
            total += nbytes;
            println!(
                "{}\ttype={:?}\tdims={:?}\tbytes={}",
                t.name, t.ggml_type, t.dims, nbytes
            );
        } else if name.contains(".ple_") {
            // optional
        } else {
            println!("{}\tMISSING", name);
        }
    }
    println!("layer_bytes_total={total}");
}

fn qwen4_plan(path: &str) {
    use rusty_engine::qwen4exp_contract::{
        layer_kind, required_global_tensor_names, required_layer_tensor_names, BLOCK_COUNT,
    };
    let f = match rusty_engine::gguf::parse_file_split(std::path::Path::new(path), 32 * 1024 * 1024)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty qwen4-plan {path}: {e}");
            std::process::exit(1);
        }
    };
    let cfg = match rusty_engine::model::ModelConfig::from_file(&f) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rusty qwen4-plan {path}: {e}");
            std::process::exit(1);
        }
    };
    if !cfg.is_qwen4exp() {
        eprintln!("rusty qwen4-plan: arch {} is not qwen4exp", cfg.arch);
        std::process::exit(2);
    }
    let has = |name: &str| f.tensors.iter().any(|t| t.name == name);
    let mut missing = 0usize;
    for name in required_global_tensor_names() {
        let ok = has(&name);
        println!("global\t{}\t{}", if ok { "ok" } else { "MISS" }, name);
        if !ok {
            missing += 1;
        }
    }
    for layer in 0..BLOCK_COUNT {
        let kind = layer_kind(layer);
        let ple_present = has(&rusty_engine::qwen4exp_contract::tn_ple_key(layer));
        for name in required_layer_tensor_names(layer, kind) {
            let is_ple = name.contains(".ple_");
            if is_ple && !ple_present {
                continue; // PLE is per-layer optional (is_ple)
            }
            let ok = has(&name);
            if !ok {
                println!("layer{}\tMISS\t{}", layer, name);
                missing += 1;
            }
        }
        if ple_present {
            println!("layer{}\tple\tpresent", layer);
        }
    }
    println!(
        "layers={BLOCK_COUNT} missing={missing} tensors_total={}",
        f.n_tensors
    );
    if missing > 0 {
        std::process::exit(1);
    }
}

fn validate(path: &str) {
    let f = match rusty_engine::gguf::parse_file_split(
        Path::new(path),
        rusty_engine::gguf::INSPECT_WINDOW,
    ) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty validate {path}: {e}");
            std::process::exit(1);
        }
    };
    let cfg = match rusty_engine::model::ModelConfig::from_file(&f) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rusty validate {path}: {e}");
            std::process::exit(1);
        }
    };
    match cfg.validate(&f) {
        problems if problems.is_empty() => {
            println!(
                "{path}: OK — [{}] {} layers, all expected tensors present with matching dims",
                cfg.arch, cfg.n_layers
            );
        }
        problems => {
            println!("{path}: {} problem(s):", problems.len());
            for p in problems.iter().take(30) {
                println!("  - {p}");
            }
            std::process::exit(1);
        }
    }
}

/// `rusty tokenize -m <model.gguf> -p "text"` — dump BPE token ids with no weight load
/// (the `PH-1305` pin pair against llama.cpp's `llama-tokenize`).
fn tokenize_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut tokens: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model_path = args.next(),
            "-p" | "--prompt" => prompt = args.next(),
            "-t" | "--tokens" => tokens = args.next(),
            other => {
                eprintln!("rusty tokenize: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    let path = match model_path {
        Some(p) => p,
        None => {
            eprintln!("usage: rusty tokenize -m <model.gguf> -p \"text\"");
            std::process::exit(2);
        }
    };
    let text = match prompt {
        Some(t) => t,
        None if tokens.is_some() => String::new(),
        None => {
            eprintln!("rusty tokenize: -p <text> is required");
            std::process::exit(2);
        }
    };
    let file = match rusty_engine::gguf::parse_file(
        Path::new(&path),
        rusty_engine::gguf::INSPECT_WINDOW,
    ) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty tokenize {path}: {e}");
            std::process::exit(1);
        }
    };
    let meta = rusty_engine::tokenizer::TokenizerMeta::from_file(&file);
    let bpe = rusty_engine::tokenizer::Bpe::from_meta(meta);
    if let Some(list) = tokens {
        let ids: Vec<u32> = list
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        for &id in &ids {
            let text = bpe.meta().token_text(id).unwrap_or("");
            let hex: String = text.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
            eprintln!("  {id} -> {hex} | {text:?}");
        }
        println!("{:?}", bpe.decode(&ids));
        std::process::exit(0);
    }
    let ids = match bpe.encode(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("rusty tokenize: {e:?}");
            std::process::exit(1);
        }
    };
    println!(
        "{}",
        ids.iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    for &id in &ids {
        let text = bpe.meta().token_text(id).unwrap_or("");
        let hex: String = text.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
        eprintln!("  {id} -> {hex}");
    }
    std::process::exit(0);
}

/// `rusty run -m <model.gguf> (-p "text" | -t "0,1,2") [--max-tokens N]` — dense greedy
/// generation. `-p` runs the BPE text pipeline (PH-306b); `-t` uses numeric token ids (PH-306).
/// JSON-escape a string for embedding in a hand-rolled JSON object.
fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// `rusty audit -m <model.gguf> -p "text"` — ActivationAudit stats dump (ECO-9.2 phase 9.3a).
/// Runs the prompt's prefill and emits one JSON object: mean/max per layer of the
/// residual-stream RMS (block entry) and of the block's delta.
fn audit_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model_path = args.next(),
            "-p" | "--prompt" => prompt = args.next(),
            other => {
                eprintln!("rusty audit: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    let (path, text) = match (model_path, prompt) {
        (Some(p), Some(t)) if !p.is_empty() && !t.is_empty() => (p, t),
        _ => {
            eprintln!("usage: rusty audit -m <model.gguf> -p \"text\"");
            std::process::exit(2);
        }
    };
    let model = match unsafe { rusty_engine::loader::MmapModel::open(Path::new(&path)) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("rusty audit {path}: {e}");
            std::process::exit(1);
        }
    };
    let mut tr = match rusty_engine::textgen::TextRunner35::from_model(&model) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("rusty audit {path}: {e}");
            std::process::exit(1);
        }
    };
    let audit = match tr.audit(&text) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("rusty audit {text}: {e}");
            std::process::exit(1);
        }
    };
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Agg {
        kind: &'static str,
        sum_entry: f64,
        sum_delta: f64,
        max_delta: f32,
        n: usize,
    }
    let mut by_layer: BTreeMap<usize, Agg> = BTreeMap::new();
    for e in &audit {
        let a = by_layer.entry(e.layer).or_insert_with(|| Agg {
            kind: e.kind,
            ..Agg::default()
        });
        a.sum_entry += e.entry_rms as f64;
        a.sum_delta += e.delta_rms as f64;
        a.max_delta = a.max_delta.max(e.delta_rms);
        a.n += 1;
    }
    let mut out = format!(
        "{{\"model\":\"{}\",\"prompt\":\"{}\",\"prompt_tokens\":{},\"layers\":[",
        json_escape(&path),
        json_escape(&text),
        audit.iter().map(|e| e.token_idx).max().map_or(0, |m| m + 1)
    );
    for (i, (layer, a)) in by_layer.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"layer\":{},\"kind\":\"{}\",\"entry_rms_mean\":{:.4},\"delta_rms_mean\":{:.4},\"delta_rms_max\":{:.4}}}",
            layer,
            a.kind,
            a.sum_entry / a.n as f64,
            a.sum_delta / a.n as f64,
            a.max_delta
        ));
    }
    out.push_str("]}");
    println!("{out}");
    std::process::exit(0);
}

/// `rusty pack-mint -m <model.gguf> -t <tensor> [--zero] (-b <block_idx> | --all)`
/// — mint one wsp-pack line for a block or for every block of a tensor.
/// Default mode: identity receipt (same bits, true base_hash) — useful for
/// validating the serve `--patch` pipeline. `--zero`: replacement is an
/// all-zero block (ablation probes for MC-6). Output lines are valid input
/// for `rusty serve --patch`.
fn pack_mint_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    let mut model_path: Option<String> = None;
    let mut tensor: Option<String> = None;
    let mut block_idx: Option<u32> = None;
    let mut zero = false;
    let mut all = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model_path = args.next(),
            "-t" | "--tensor" => tensor = args.next(),
            "-b" | "--block" => {
                block_idx = args.next().and_then(|v| v.parse::<u32>().ok());
            }
            "--zero" => zero = true,
            "--all" => all = true,
            other => {
                eprintln!("rusty pack-mint: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    let (path, name) = match (model_path, tensor) {
        (Some(p), Some(t)) if !p.is_empty() && !t.is_empty() => (p, t),
        _ => {
            eprintln!(
                "usage: rusty pack-mint -m <model.gguf> -t <tensor> (-b <idx> | --all) [--zero]"
            );
            std::process::exit(2);
        }
    };
    let model = match unsafe { rusty_engine::loader::MmapModel::open(Path::new(&path)) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("rusty pack-mint {path}: {e}");
            std::process::exit(1);
        }
    };
    let entry = match model.header().tensors.iter().find(|t| t.name == name) {
        Some(e) => e,
        None => {
            eprintln!("rusty pack-mint: tensor '{name}' not found");
            std::process::exit(1);
        }
    };
    let block_bytes = match rusty_engine::quant::block_info(entry.ggml_type) {
        Some(b) => b.bytes,
        None => {
            eprintln!(
                "rusty pack-mint: tensor '{name}' ggml_type {} unsupported",
                entry.ggml_type
            );
            std::process::exit(1);
        }
    };
    let bytes = match model.tensor_bytes(&name) {
        Some(b) => b,
        None => {
            eprintln!("rusty pack-mint: tensor '{name}' bytes out of bounds");
            std::process::exit(1);
        }
    };
    let total = bytes.len() / block_bytes;
    let emit = |blk: usize| {
        let start = blk * block_bytes;
        let block = &bytes[start..start + block_bytes];
        let base = rusty_engine::patch::sha256_hex(block);
        let bits: String = if zero {
            "00".repeat(block_bytes)
        } else {
            block.iter().map(|b| format!("{b:02x}")).collect()
        };
        println!("{name} {blk} {bits} {base}");
    };
    if all {
        if block_idx.is_some() {
            eprintln!("rusty pack-mint: -b/--block and --all are mutually exclusive");
            std::process::exit(2);
        }
        for blk in 0..total {
            emit(blk);
        }
        std::process::exit(0);
    }
    let blk = match block_idx {
        Some(b) => b as usize,
        None => {
            eprintln!(
                "usage: rusty pack-mint -m <model.gguf> -t <tensor> (-b <idx> | --all) [--zero]"
            );
            std::process::exit(2);
        }
    };
    if blk >= total {
        eprintln!("rusty pack-mint: block {blk} out of range (total {total})");
        std::process::exit(1);
    }
    emit(blk);
    std::process::exit(0);
}

/// `rusty patch-stage <src.gguf> <pack.wsp> <dst.gguf>` — validate every WSP
/// block against the base model, then stream a patched copy into `dst`.
/// The base file is never modified (rollback = drop `dst`); the printed
/// manifest carries the pack hash + patched block count for the audit trail.
fn patch_stage_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    let (src, pack_file, dst) = match (args.next(), args.next(), args.next()) {
        (Some(a), Some(b), Some(c)) if !a.is_empty() && !b.is_empty() && !c.is_empty() => (a, b, c),
        _ => {
            eprintln!("usage: rusty patch-stage <src.gguf> <pack.wsp> <dst.gguf>");
            std::process::exit(2);
        }
    };
    let data = match std::fs::read_to_string(&pack_file) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("rusty patch-stage: read {pack_file}: {e}");
            std::process::exit(1);
        }
    };
    let pack = match rusty_engine::patch::parse_wsp(&data) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rusty patch-stage: parse {pack_file}: {e}");
            std::process::exit(1);
        }
    };
    let tensors: Vec<&str> = pack.tensor_names().into_iter().collect();
    match rusty_engine::patch::stage_patch(Path::new(&src), Path::new(&dst), &pack) {
        Ok(n) => {
            println!(
                "{{\"ok\":true,\"src\":\"{src}\",\"dst\":\"{dst}\",\"pack\":\"{pack_file}\",\"pack_sha256\":\"{}\",\"blocks_patched\":{n},\"tensors\":{:?}}}",
                rusty_engine::patch::sha256_hex(data.as_bytes()),
                tensors
            );
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("rusty patch-stage: {e}");
            let _ = std::fs::remove_file(&dst);
            std::process::exit(1);
        }
    }
}

fn run<A: Iterator<Item = String>>(mut args: A) -> ! {
    let mut model_path: Option<String> = None;
    let mut tokens: Vec<u32> = Vec::new();
    let mut prompt: Option<String> = None;
    let mut max_new = 8usize;
    let mut top_k = 0usize;
    let mut vision_prefix: Option<String> = None;
    let mut vision_at: Option<usize> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model_path = args.next(),
            "--vision-prefix" => vision_prefix = args.next(),
            "--vision-at" => {
                vision_at = args.next().and_then(|v| v.parse::<usize>().ok());
                if vision_at.is_none() {
                    eprintln!("rusty run: bad --vision-at");
                    std::process::exit(2);
                }
            }
            "-p" | "--prompt" => prompt = args.next(),
            "-t" | "--tokens" => {
                if let Some(spec) = args.next() {
                    tokens = spec
                        .split(',')
                        .map(|x| x.trim())
                        .filter(|x| !x.is_empty())
                        .map(|x| {
                            x.parse::<u32>().unwrap_or_else(|_| {
                                eprintln!("rusty run: bad token id '{x}'");
                                std::process::exit(2)
                            })
                        })
                        .collect();
                }
            }
            "--max-tokens" => {
                max_new = args.next().map_or(8, |v| {
                    v.parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("rusty run: bad --max-tokens");
                        std::process::exit(2)
                    })
                })
            }
            "--top-k" => {
                top_k = args.next().map_or(5, |v| {
                    v.parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("rusty run: bad --top-k");
                        std::process::exit(2)
                    })
                })
            }
            other => {
                eprintln!("rusty run: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    let path = match model_path {
        Some(p) if !p.is_empty() => p,
        _ => {
            eprintln!(
                "usage: rusty run -m <model.gguf> (-p \"text\" | -t \"0,1,2\") [--max-tokens N]"
            );
            std::process::exit(2);
        }
    };
    let model = match unsafe { rusty_engine::loader::MmapModel::open(Path::new(&path)) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("rusty run {path}: {e}");
            std::process::exit(1);
        }
    };
    // Text pipeline (PH-306b): needs tokenizer.ggml.* meta. PH-1304: `qwen35` arches
    // route to the hybrid runner (delta-state GDN + gated full attention).
    if let Some(text) = prompt {
        let cfg = rusty_engine::model::ModelConfig::from_file(model.header()).ok();
        let q35 = cfg.as_ref().map(|c| c.arch == "qwen35").unwrap_or(false);
        if q35 {
            let mut tr = match rusty_engine::textgen::TextRunner35::from_model(&model) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("rusty run {path}: {e}");
                    std::process::exit(1);
                }
            };
            if let Some(vp) = vision_prefix.as_deref() {
                let d_model = cfg.as_ref().map(|c| c.d_model).unwrap_or(0);
                let vs = match rusty_engine::textgen::load_vision_prefix(vp, d_model) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("rusty run {path}: {e}");
                        std::process::exit(2);
                    }
                };
                if let Err(e) = tr.set_vision_prefix(vs) {
                    eprintln!("rusty run {path}: {e}");
                    std::process::exit(2);
                }
                if let Some(at) = vision_at {
                    tr.set_vision_at(at);
                }
            }
            if top_k > 0 {
                let steps = match tr.trace_text(&text, max_new, top_k) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("rusty run {path}: {e}");
                        std::process::exit(1);
                    }
                };
                for (i, s) in steps.iter().enumerate() {
                    let top: Vec<String> =
                        s.top.iter().map(|(t, l)| format!("{t}:{l:.6}")).collect();
                    println!("{i}\t{}\t{}", s.token, top.join(" "));
                }
                std::process::exit(0);
            }
            match tr.run_text(&text, max_new) {
                Ok(got) => println!("[{}] {}", tr.runner.n_layers, got),
                Err(e) => {
                    eprintln!("rusty run {path}: {e}");
                    std::process::exit(1);
                }
            }
            std::process::exit(0);
        }
        let tr = match rusty_engine::textgen::TextRunner::from_model(&model) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("rusty run {path}: {e}");
                std::process::exit(1);
            }
        };
        match tr.run_text(&text, max_new) {
            Ok(got) => println!("[{}] {}", tr.runner.n_layers, got),
            Err(e) => {
                eprintln!("rusty run {path}: {e}");
                std::process::exit(1);
            }
        }
        std::process::exit(0);
    }
    if tokens.is_empty() {
        eprintln!("rusty run: no prompt (use -p \"text\" or -t \"id,id,...\")");
        std::process::exit(2);
    }
    let cfg = match rusty_engine::model::ModelConfig::from_file(model.header()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("rusty run {path}: config: {e}");
            std::process::exit(1);
        }
    };
    if let Some(prob) = cfg.validate(model.header()).first() {
        eprintln!("rusty run {path}: geometry invalid: {prob}");
        std::process::exit(1);
    }
    if cfg.arch == "qwen35" {
        let runner = match rusty_engine::runner35::Q35Runner::from_model(&model, &cfg) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("rusty run {path}: runner35: {e}");
                std::process::exit(1);
            }
        };
        let mut dec = rusty_engine::runner35::Q35Decoder::new(&runner);
        let out = dec.generate_incremental(&tokens, max_new);
        let ids: Vec<String> = out.iter().map(|t| t.to_string()).collect();
        println!(
            "[{}] {} layers (hybrid) — prompt {:?} -> {}",
            cfg.arch,
            cfg.n_layers,
            tokens,
            ids.join(",")
        );
        std::process::exit(0);
    }
    let runner = match rusty_engine::runner::DenseRunner::from_model(&model, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("rusty run {path}: runner: {e}");
            std::process::exit(1);
        }
    };
    let out = runner.generate(&tokens, max_new);
    let ids: Vec<String> = out.iter().map(|t| t.to_string()).collect();
    println!(
        "[{}] {} layers — prompt {:?} -> {}",
        cfg.arch,
        cfg.n_layers,
        tokens,
        ids.join(",")
    );
    std::process::exit(0);
}

/// `rusty serve [--port N] [--host H]` — pump `crate::http::route` (PH-501a).
/// Stage a patched copy of `src_model` using the wsp pack at `pack_file`.
/// Writes `patched_<pid>.gguf` next to the current executable (inside the
/// repo's target dir), returns its path. Fail-closed before any bytes land.
fn stage_patch_from_file(
    src_model: &std::path::Path,
    pack_file: &std::path::Path,
) -> std::path::PathBuf {
    let data = std::fs::read_to_string(pack_file).unwrap_or_else(|e| {
        eprintln!("rusty serve: read patch pack {pack_file:?}: {e}");
        std::process::exit(1);
    });
    let pack = rusty_engine::patch::parse_wsp(&data).unwrap_or_else(|e| {
        eprintln!("rusty serve: parse patch pack {pack_file:?}: {e}");
        std::process::exit(1);
    });
    let exe = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("rusty serve: current_exe: {e}");
        std::process::exit(1);
    });
    let dir = exe.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| {
        eprintln!("rusty serve: cannot resolve exe dir");
        std::process::exit(1);
    });
    let dst = dir.join(format!("patched_{}.gguf", std::process::id()));
    match rusty_engine::patch::stage_patch(src_model, &dst, &pack) {
        Ok(n) => {
            eprintln!(
                "rusty serve: staged patched model {dst:?} ({n} block{} patched)",
                if n == 1 { "" } else { "s" }
            );
            dst
        }
        Err(e) => {
            eprintln!("rusty serve: patch staging failed: {e}");
            let _ = std::fs::remove_file(&dst);
            std::process::exit(1);
        }
    }
}

/// Band 233 (PH-507): LAN-first — binds `0.0.0.0` by default like `llama_serve`,
/// so the GSV hub and Wi-Fi/edge peers address it by the machine's local address;
/// `--host 127.0.0.1` keeps the old loopback-only posture. Serves one connection
/// per request.
fn serve_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    // EN-8: default moved 8090 → 8092 — loopback :8090 permanently belongs to rebook
    // (RB-5 axum `rust_book view`); the dense lane must never fight it again.
    let mut port = 8092u16;
    let mut host = "0.0.0.0".to_string();
    let mut model_path: Option<String> = None;
    let mut patch_file: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut vision_prefix: Option<String> = None;
    let mut vision_at: Option<usize> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" | "-p" => {
                port = args.next().map_or(8092, |v| {
                    v.parse::<u16>().unwrap_or_else(|_| {
                        eprintln!("rusty serve: bad --port");
                        std::process::exit(2)
                    })
                })
            }
            "--host" => host = args.next().unwrap_or_else(|| "0.0.0.0".to_string()),
            "--model" | "-m" => model_path = args.next(),
            "--patch" => patch_file = args.next(),
            "--api-key" => api_key = args.next(),
            "--vision-prefix" => vision_prefix = args.next(),
            "--vision-at" => {
                vision_at = args.next().and_then(|v| v.parse::<usize>().ok());
                if vision_at.is_none() {
                    eprintln!("rusty serve: bad --vision-at");
                    std::process::exit(2);
                }
            }
            other => {
                eprintln!("rusty serve: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    // Opt-in auth: --api-key wins, else RUSTY_API_KEY from the environment.
    // Handed to serve.rs through the env var it reads once at first request.
    if let Some(k) = &api_key {
        std::env::set_var("RUSTY_API_KEY", k);
    }
    let key_set = std::env::var("RUSTY_API_KEY")
        .map(|k| !k.trim().is_empty())
        .unwrap_or(false);
    if !rusty_engine::serve::is_loopback_host(&host) && !key_set {
        eprintln!(
            "SECURITY WARNING: rusty serve on {host}:{port} (non-loopback) with NO API key — \
             anyone who can reach this port can run inference. Set --api-key / RUSTY_API_KEY, \
             or --host 127.0.0.1, and never expose raw to the internet."
        );
    }
    let addr = format!("{host}:{port}");
    rusty_engine::log::log_line(
        "serve",
        &format!(
            "bind http://{addr} model={}",
            model_path.as_deref().unwrap_or("<stub>")
        ),
    );
    println!(
        "{} — serving on http://{addr} (Ctrl-C to stop)",
        rusty_engine::banner()
    );
    // With a model, wire real BPE→generate→decode (PH-501b); else the stub route.
    // PH-1306: `qwen35` arches bind the hybrid [`TextRunner35`] on the same serve wire —
    // MiniCPM-V 4.7-1B runs OpenAI-shaped chat through one `rusty serve` command.
    let staged_path: Option<std::path::PathBuf> = match (&model_path, &patch_file) {
        (Some(mp), Some(pf)) => Some(stage_patch_from_file(
            std::path::Path::new(mp),
            std::path::Path::new(pf),
        )),
        _ => None,
    };
    let model_path = match &staged_path {
        Some(dst) => Some(dst.to_string_lossy().into_owned()),
        None => model_path,
    };
    let result = match &model_path {
        Some(p) => match unsafe { rusty_engine::loader::MmapModel::open(Path::new(p)) } {
            Ok(m) => {
                let cfg = rusty_engine::model::ModelConfig::from_file(m.header()).ok();
                let hybrid = cfg.as_ref().map(|c| c.arch == "qwen35").unwrap_or(false);
                if hybrid {
                    match rusty_engine::textgen::TextRunner35::from_model(&m) {
                        Ok(mut tr) => {
                            if let Some(vp) = vision_prefix.as_deref() {
                                let d_model = cfg.as_ref().map(|c| c.d_model).unwrap_or(0);
                                let vs =
                                    match rusty_engine::textgen::load_vision_prefix(vp, d_model) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            eprintln!("rusty serve: {e}");
                                            std::process::exit(2);
                                        }
                                    };
                                if let Err(e) = tr.set_vision_prefix(vs) {
                                    eprintln!("rusty serve: {e}");
                                    std::process::exit(2);
                                }
                                if let Some(at) = vision_at {
                                    tr.set_vision_at(at);
                                }
                                rusty_engine::log::log_line(
                                    "model",
                                    &format!("vision prefix loaded: {vp}"),
                                );
                            }
                            rusty_engine::log::log_line(
                                "model",
                                &format!("{p} qwen35 hybrid {} layers", tr.runner.n_layers),
                            );
                            println!("  model: {p} ({} layers, hybrid)", tr.runner.n_layers);
                            rusty_engine::serve::serve_with_model(&addr, &tr)
                        }
                        Err(e) => {
                            rusty_engine::log::log_line(
                                "model",
                                &format!("{p} hybrid load failed: {e}"),
                            );
                            eprintln!("rusty serve: model load: {e}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    match rusty_engine::textgen::TextRunner::from_model(&m) {
                        Ok(tr) => {
                            rusty_engine::log::log_line(
                                "model",
                                &format!("{p} dense {} layers", tr.runner.n_layers),
                            );
                            println!("  model: {p} ({} layers)", tr.runner.n_layers);
                            rusty_engine::serve::serve_with_model(&addr, &tr)
                        }
                        Err(e) => {
                            rusty_engine::log::log_line("model", &format!("{p} load failed: {e}"));
                            eprintln!("rusty serve: model load: {e}");
                            std::process::exit(1);
                        }
                    }
                }
            }
            Err(e) => {
                rusty_engine::log::log_line("model", &format!("{p} open failed: {e}"));
                eprintln!("rusty serve: open {p}: {e}");
                std::process::exit(1);
            }
        },
        None => rusty_engine::serve::serve(&addr),
    };
    if let Err(e) = result {
        rusty_engine::log::log_line("serve", &format!("serve error on {addr}: {e}"));
        eprintln!("rusty serve {addr}: {e}");
        std::process::exit(1);
    }
    std::process::exit(0);
}

/// `rusty worker [--live] [--peer-id ID] [--hub URL] [--serve URL] [--model ID]
/// [--token-env VAR] [--memory-mb N]` — the hub-edge worker/APK role (2026-10-16).
/// Dry-run by default: prints the register/join/heartbeat/poll plan (token masked) with
/// no socket. `--live` runs the blocking register → join → heartbeat/poll loop against the
/// GSV hub `/api/edge` (which fronts poolAI `/api/v1`; never `:8091` off-box).
fn worker_cmd<A: Iterator<Item = String>>(mut args: A) -> ! {
    let mut live = false;
    let mut peer_id = "rusty-01".to_string();
    let mut hub: Option<String> = None;
    let mut serve_url: Option<String> = None;
    let mut model = "rusty-05".to_string();
    let mut token_env = "GSV_EDGE_TOKEN".to_string();
    let mut mem_mb = 0usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--live" => live = true,
            "--peer-id" => peer_id = args.next().unwrap_or(peer_id),
            "--hub" => hub = args.next(),
            "--serve" => serve_url = args.next(),
            "--model" | "-m" => model = args.next().unwrap_or(model),
            "--token-env" => token_env = args.next().unwrap_or(token_env),
            "--memory-mb" => mem_mb = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            other => {
                eprintln!("rusty worker: unknown arg '{other}'");
                std::process::exit(2);
            }
        }
    }
    let token = env::var(&token_env).unwrap_or_default();
    let mut cfg = rusty_engine::worker::WorkerConfig::local(peer_id, token);
    if let Some(h) = hub {
        cfg.hub = h;
    }
    if let Some(s) = serve_url {
        cfg.serve_url = s;
    }
    cfg.model = model;
    if mem_mb > 0 {
        cfg.max_memory_mb = mem_mb;
    }
    println!(
        "{} — worker ({})",
        rusty_engine::banner(),
        if live { "LIVE" } else { "dry-run" }
    );
    if !live {
        for line in rusty_engine::worker::plan_lines(&cfg, cfg.max_memory_mb) {
            println!("  {line}");
        }
        println!("  (dry-run: no sockets; add --live to register + poll)");
        std::process::exit(0);
    }
    match rusty_engine::worker::join_once(&cfg, cfg.max_memory_mb) {
        Ok(_) => println!(
            "  registered as {} ({})",
            cfg.peer_id,
            rusty_engine::worker::ORIGIN
        ),
        Err(e) => {
            eprintln!("rusty worker: {e}");
            std::process::exit(1);
        }
    }
    let hb_every = (rusty_engine::worker::HEARTBEAT_SECS / rusty_engine::worker::POLL_SECS).max(1);
    let mut tick = 0u64;
    loop {
        if tick % hb_every == 0 {
            match rusty_engine::worker::heartbeat_once(&cfg, cfg.max_memory_mb) {
                Ok(st) if (200..300).contains(&st) => {}
                Ok(st) => eprintln!("rusty worker: heartbeat HTTP {st}"),
                Err(e) => eprintln!("rusty worker: heartbeat {e}"),
            }
        }
        match rusty_engine::worker::poll_once(&cfg, true) {
            Ok(line) if !line.is_empty() => println!("  {line}"),
            Ok(_) => {}
            Err(e) => eprintln!("rusty worker: poll {e}"),
        }
        tick += 1;
        std::thread::sleep(std::time::Duration::from_secs(
            rusty_engine::worker::POLL_SECS,
        ));
    }
}

fn transplant_mirror(skel_path: &str, tensors_json: &str, chunks_dir: &str, out_path: &str) {
    use rusty_engine::gguf::{
        parse_file, read_tensor_bytes, GgufWriter, TensorData, TensorWrite, INSPECT_WINDOW,
    };
    let skel_path_p = std::path::Path::new(skel_path);
    let skel = match parse_file(skel_path_p, INSPECT_WINDOW) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rusty transplant-mirror: open skeleton {skel_path}: {e}");
            std::process::exit(1);
        }
    };
    let tj_bytes = match std::fs::read(tensors_json) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("rusty transplant-mirror: read {tensors_json}: {e}");
            std::process::exit(1);
        }
    };
    let tj: serde_json::Value = match serde_json::from_slice(&tj_bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("rusty transplant-mirror: parse {tensors_json}: {e}");
            std::process::exit(1);
        }
    };
    let arr = match tj.as_array() {
        Some(a) => a,
        None => {
            eprintln!("rusty transplant-mirror: {tensors_json} must be a JSON array");
            std::process::exit(2);
        }
    };
    let mut map: std::collections::BTreeMap<String, (Vec<usize>, u32, usize, Vec<String>)> =
        std::collections::BTreeMap::new();
    for item in arr {
        let name = item.get("tensor").and_then(|x| x.as_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let dims: Vec<usize> = item
            .get("dims")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let numel: usize = item.get("numel").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let ggml = 0u32; // only f32 chunks supported in this path
        let chunks: Vec<String> = item
            .get("chunks")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        map.insert(name.to_string(), (dims, ggml, numel, chunks));
    }

    let mut w = GgufWriter::new_v3().with_alignment(skel.alignment());
    for (k, v) in &skel.metadata {
        w.add_kv(k.clone(), v.clone());
    }
    let mut replaced = 0usize;
    let mut kept = 0usize;
    let mut report: Vec<serde_json::Value> = Vec::new();
    for t in &skel.tensors {
        let mut did = false;
        if let Some((dims, ggml, numel, chunks)) = map.get(&t.name) {
            if &t.dims == dims && t.ggml_type == *ggml && !chunks.is_empty() {
                let mut bytes: Vec<u8> = Vec::with_capacity(numel * 4);
                let mut ok = true;
                for ch in chunks {
                    let p = std::path::Path::new(chunks_dir).join(format!("{ch}.bin"));
                    match std::fs::read(&p) {
                        Ok(b) => bytes.extend_from_slice(&b),
                        Err(e) => {
                            eprintln!("rusty transplant-mirror: read chunk {p:?}: {e}");
                            ok = false;
                            break;
                        }
                    }
                }
                let expected = numel * 4;
                if ok && bytes.len() == expected {
                    w.add_tensor(TensorWrite {
                        name: t.name.clone(),
                        dims: t.dims.clone(),
                        ggml_type: t.ggml_type,
                        data: TensorData::Raw(bytes.clone()),
                    });
                    report.push(serde_json::json!({"tensor":t.name,"status":"transplanted","bytes":bytes.len(),"chunks":chunks.len()}));
                    replaced += 1;
                    did = true;
                } else if ok {
                    eprintln!(
                        "rusty transplant-mirror: {} byte mismatch got {} expected {}",
                        t.name,
                        bytes.len(),
                        expected
                    );
                    std::process::exit(1);
                }
            }
        }
        if !did {
            // keep skeleton tensor bytes
            let bytes = match read_tensor_bytes(skel_path_p, &skel, &t.name) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!(
                        "rusty transplant-mirror: read skeleton tensor {}: {e}",
                        t.name
                    );
                    std::process::exit(1);
                }
            };
            w.add_tensor(TensorWrite {
                name: t.name.clone(),
                dims: t.dims.clone(),
                ggml_type: t.ggml_type,
                data: TensorData::Raw(bytes),
            });
            report.push(serde_json::json!({"tensor":t.name,"status":"kept_skeleton"}));
            kept += 1;
        }
    }
    match w.write_to_file(std::path::Path::new(out_path)) {
        Ok(wr) => {
            let out = serde_json::json!({
                "schema":"gasv.transplant-mirror.v1",
                "out":out_path,
                "replaced":replaced,
                "kept_skeleton":kept,
                "n_tensors":wr.n_tensors,
                "bytes_written":wr.bytes_written,
                "report":report
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".into())
            );
        }
        Err(e) => {
            eprintln!("rusty transplant-mirror: write {out_path}: {e}");
            std::process::exit(1);
        }
    }
}

fn artifact_report(
    path: &str,
    kind: &str,
    runnable: bool,
    source: &str,
    coverage: &str,
    transplant_sha: &str,
) {
    use rusty_engine::gguf::{parse_file, INSPECT_WINDOW};
    let p = std::path::Path::new(path);
    let g = match parse_file(p, INSPECT_WINDOW) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("rusty artifact-report: open {path}: {e}");
            std::process::exit(1);
        }
    };
    let bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let sha256 = std::fs::read(p)
        .ok()
        .map(|b| rusty_engine::patch::sha256_hex(&b))
        .unwrap_or_default();
    let arch = g
        .get("general.architecture")
        .and_then(|v| match v {
            rusty_engine::gguf::Value::Str(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("unknown");
    let seed = g
        .get("gsv.seed")
        .and_then(|v| match v {
            rusty_engine::gguf::Value::U64(x) => Some(*x),
            rusty_engine::gguf::Value::U32(x) => Some(*x as u64),
            _ => None,
        })
        .unwrap_or(0);
    let ctx = g
        .get("gsv.context_length")
        .and_then(|v| match v {
            rusty_engine::gguf::Value::U32(x) => Some(*x),
            rusty_engine::gguf::Value::U64(x) => Some(*x as u32),
            _ => None,
        })
        .unwrap_or(0);
    let mut dtypes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for t in &g.tensors {
        dtypes.insert(format!("{}", t.ggml_type));
    }
    let report = build_artifact_report(
        path,
        kind,
        runnable,
        arch,
        seed,
        ctx,
        g.tensors.len(),
        bytes,
        &sha256,
        dtypes.into_iter().collect::<Vec<_>>(),
        source,
        coverage,
        transplant_sha,
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
    );
}

/// GASV-F1: pure artifact-contract builder. Kept separate from file I/O so
/// the schema (especially the honesty fields) can be unit-tested.
#[allow(clippy::too_many_arguments)]
fn build_artifact_report(
    path: &str,
    kind: &str,
    runnable: bool,
    arch: &str,
    seed: u64,
    ctx: u32,
    tensor_count: usize,
    bytes: u64,
    sha256: &str,
    ggml_types: Vec<String>,
    source: &str,
    coverage: &str,
    transplant_sha: &str,
) -> serde_json::Value {
    serde_json::json!({
        "schema": "gasv.artifact-manifest.v1",
        "kind": kind,
        "runnable": runnable,
        "artifact": path,
        "arch": arch,
        "seed": seed,
        "context_length": ctx,
        "tensor_count": tensor_count,
        "bytes": bytes,
        "sha256": sha256,
        "ggml_types": ggml_types,
        "source": source,
        "coverage": coverage,
        "transplant_report_sha256": transplant_sha,
        "nanojev_role": "eval-oracle-only",
        "no_quality_parity_claim": true,
    })
}

fn quantize_export(inp: &str, out_path: &str, quant: &str, report_path: Option<&str>) {
    use rusty_engine::gguf::{
        parse_file, read_tensor_bytes, GgufWriter, TensorData, TensorWrite, INSPECT_WINDOW,
    };
    use rusty_engine::quant::{bytes_for_numel, dequant, quantize};
    let (target_type, quant_policy): (u32, &str) = match quant {
        "q4_0" | "Q4_0" => (2, "q4_0"),
        "q8_0" | "Q8_0" => (8, "q8_0"),
        "q4_k" | "Q4_K" => (12, "q4_k"),
        // Q4_K_M without imatrix: fallback to Q4_K for all tensors.
        // Full Q4_K_M mixed policy (Q6_K for selected tensors) requires Q6_K encoder + imatrix.
        "q4_k_m" | "Q4_K_M" => (12, "q4_k_m-no-imatrix-fallback=q4_k"),
        _ => {
            eprintln!(
                "rusty quantize-export: unsupported quant '{quant}' (supported: q4_0, q8_0, q4_k, q4_k_m[fallback])"
            );
            std::process::exit(2);
        }
    };
    let inp_p = std::path::Path::new(inp);
    let src = match parse_file(inp_p, INSPECT_WINDOW) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rusty quantize-export: open {inp}: {e}");
            std::process::exit(1);
        }
    };
    let mut w = GgufWriter::new_v3().with_alignment(src.alignment());
    for (k, v) in &src.metadata {
        w.add_kv(k.clone(), v.clone());
    }
    let mut report_rows: Vec<serde_json::Value> = Vec::new();
    let mut total_src_bytes: usize = 0;
    let mut total_out_bytes: usize = 0;
    for t in &src.tensors {
        let raw = match read_tensor_bytes(inp_p, &src, &t.name) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("rusty quantize-export: read tensor {}: {e}", t.name);
                std::process::exit(1);
            }
        };
        total_src_bytes += raw.len();
        let numel: usize = t.dims.iter().product::<usize>();
        // GASV-G32: projector/vision GGUFs store weights as F16 (1) or BF16 (30),
        // not F32. `quant::dequant` already widens both losslessly to f32, so
        // accept them here instead of refusing to produce a 4-bit vision block.
        if !matches!(t.ggml_type, 0 | 1 | 30) {
            eprintln!(
                "rusty quantize-export: tensor {} is ggml_type {} (supported sources: F32=0, F16=1, BF16=30)",
                t.name, t.ggml_type
            );
            std::process::exit(1);
        }
        let f32s = match dequant(t.ggml_type, &raw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("rusty quantize-export: dequant {}: {}", t.name, e.message);
                std::process::exit(1);
            }
        };
        if f32s.len() != numel {
            eprintln!(
                "rusty quantize-export: tensor {} dequant gave {} values, expected {}",
                t.name,
                f32s.len(),
                numel
            );
            std::process::exit(1);
        }
        // Q4_K super-block is 256; small tensors fall back to Q8_0 (or keep F32).
        let (actual_type, qbytes) = if target_type == 12 && numel % 256 != 0 {
            let fb = if numel % 32 == 0 { 8u32 } else { 0u32 };
            let b = if fb == 0 {
                // keep F32 raw
                let mut raw_f32 = Vec::with_capacity(numel * 4);
                for &v in &f32s {
                    raw_f32.extend_from_slice(&v.to_le_bytes());
                }
                raw_f32
            } else {
                match quantize(fb, &f32s) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!(
                            "rusty quantize-export: fallback quantize {}: {}",
                            t.name, e.message
                        );
                        std::process::exit(1);
                    }
                }
            };
            (fb, b)
        } else {
            match quantize(target_type, &f32s) {
                Ok(b) => (target_type, b),
                Err(e) => {
                    eprintln!("rusty quantize-export: quantize {}: {}", t.name, e.message);
                    std::process::exit(1);
                }
            }
        };
        let expected = match bytes_for_numel(actual_type, numel) {
            Some(n) => n,
            None => {
                eprintln!(
                    "rusty quantize-export: cannot size {} numel={numel} type={actual_type}",
                    t.name
                );
                std::process::exit(1);
            }
        };
        if qbytes.len() != expected {
            eprintln!(
                "rusty quantize-export: {} quantized bytes {} != expected {}",
                t.name,
                qbytes.len(),
                expected
            );
            std::process::exit(1);
        }
        let back = match dequant(actual_type, &qbytes) {
            Ok(v) => v,
            Err(e) => {
                eprintln!(
                    "rusty quantize-export: dequant check {}: {}",
                    t.name, e.message
                );
                std::process::exit(1);
            }
        };
        let mut max_abs: f32 = 0.0;
        let mut sum_abs: f64 = 0.0;
        let ncmp = f32s.len().min(back.len());
        for i in 0..ncmp {
            let d = (f32s[i] - back[i]).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
        }
        let mean_abs = if ncmp > 0 { sum_abs / ncmp as f64 } else { 0.0 };
        total_out_bytes += qbytes.len();
        report_rows.push(serde_json::json!({
            "tensor": t.name,
            "dims": t.dims,
            "numel": numel,
            "src_ggml_type": 0,
            "dst_ggml_type": actual_type,
            "requested_ggml_type": target_type,
            "fallback": actual_type != target_type,
            "src_bytes": raw.len(),
            "dst_bytes": qbytes.len(),
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
        }));
        w.add_tensor(TensorWrite {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ggml_type: actual_type,
            data: TensorData::Raw(qbytes),
        });
    }
    match w.write_to_file(std::path::Path::new(out_path)) {
        Ok(wr) => {
            let out_sha = std::fs::read(out_path)
                .ok()
                .map(|b| rusty_engine::patch::sha256_hex(&b))
                .unwrap_or_default();
            let report = serde_json::json!({
                "schema": "gasv.quant-export-report.v1",
                "input": inp,
                "output": out_path,
                "quant": quant,
                "quant_policy": quant_policy,
                "target_ggml_type": target_type,
                "n_tensors": wr.n_tensors,
                "bytes_written": wr.bytes_written,
                "sha256": out_sha,
                "total_src_bytes": total_src_bytes,
                "total_out_bytes": total_out_bytes,
                "compression_ratio": if total_out_bytes > 0 { total_src_bytes as f64 / total_out_bytes as f64 } else { 0.0 },
                "tensors": report_rows,
            });
            if let Some(rp) = report_path {
                if let Err(e) = std::fs::write(
                    rp,
                    serde_json::to_string_pretty(&report).unwrap_or_default(),
                ) {
                    eprintln!("rusty quantize-export: write report {rp}: {e}");
                    std::process::exit(1);
                }
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
            );
        }
        Err(e) => {
            eprintln!("rusty quantize-export: write {out_path}: {e}");
            std::process::exit(1);
        }
    }
}

/// `rusty artifact-chunks` — GASV-G20: emit a content-addressed artifact-source
/// manifest for one GGUF tensor: slice its raw bytes into <=max pieces, hash
/// each piece with SHA-256 to form the chunk key, and report (key, offset, len)
/// so GSV can range-serve chunks from the artifact without duplicating them.
fn artifact_chunks(inp: &str, tensor_name: &str, max: usize) {
    use rusty_engine::gguf::{parse_file, INSPECT_WINDOW};
    use std::io::{Read, Seek, SeekFrom};
    let inp_p = std::path::Path::new(inp);
    let header = match parse_file(inp_p, INSPECT_WINDOW) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("rusty artifact-chunks: open {inp}: {e}");
            std::process::exit(1);
        }
    };
    let (start, end) = match header.tensor_data_range(tensor_name) {
        Some(r) => r,
        None => {
            eprintln!("rusty artifact-chunks: tensor `{tensor_name}` not found / unsized");
            std::process::exit(1);
        }
    };
    let entry = header
        .tensors
        .iter()
        .find(|t| t.name == tensor_name)
        .expect("entry exists");
    let total = end - start;
    let max = max.max(1);
    let mut f = match std::fs::File::open(inp_p) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("rusty artifact-chunks: read {inp}: {e}");
            std::process::exit(1);
        }
    };
    let mut chunks = Vec::new();
    let mut off = start;
    while off < end {
        let len = max.min(end - off);
        let mut buf = vec![0u8; len];
        if let Err(e) = f
            .seek(SeekFrom::Start(off as u64))
            .and_then(|_| f.read_exact(&mut buf))
        {
            eprintln!(
                "rusty artifact-chunks: range read {off}..{}: {e}",
                off + len
            );
            std::process::exit(1);
        }
        let key = rusty_engine::patch::sha256_hex(&buf);
        chunks.push(serde_json::json!({
            "key": key,
            "offset": off as u64,
            "len": len as u64,
        }));
        off += len;
    }
    let out = serde_json::json!({
        "schema": "gasv.artifact-chunks.v1",
        "artifact": inp,
        "tensor": tensor_name,
        "dims": entry.dims,
        "ggml_type": entry.ggml_type,
        "bytes": total,
        "max_chunk_bytes": max,
        "chunks": chunks,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
}

fn assemble_copy(
    inp: &str,
    out_path: &str,
    report_path: Option<&str>,
    add_kv: &[(String, String)],
) {
    use rusty_engine::gguf::{
        parse_file, read_tensor_bytes, GgufWriter, TensorData, TensorWrite, Value, INSPECT_WINDOW,
    };
    let inp_p = std::path::Path::new(inp);
    let src = match parse_file(inp_p, INSPECT_WINDOW) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rusty assemble-copy: open {inp}: {e}");
            std::process::exit(1);
        }
    };
    let mut w = GgufWriter::new_v3().with_alignment(src.alignment());
    for (k, v) in &src.metadata {
        // Skip existing GSV provenance keys we'll replace
        if k.starts_with("gsv.assemble.") {
            continue;
        }
        w.add_kv(k.clone(), v.clone());
    }
    for (k, v) in add_kv {
        w.add_kv(k.clone(), Value::Str(v.clone()));
    }
    w.add_kv(
        "gsv.assemble.schema",
        Value::Str("gasv.assemble-copy.v1".into()),
    );
    w.add_kv("gsv.assemble.source", Value::Str(inp.to_string()));
    w.add_kv(
        "gsv.assemble.mode",
        Value::Str("direct-copy-raw-bytes".into()),
    );

    let mut tensor_rows: Vec<serde_json::Value> = Vec::new();
    for t in &src.tensors {
        let numel: usize = t.dims.iter().product();
        let byte_len = match rusty_engine::quant::bytes_for_numel(t.ggml_type, numel) {
            Some(n) => n,
            None => {
                eprintln!(
                    "rusty assemble-copy: cannot size tensor {} type {} dims {:?}",
                    t.name, t.ggml_type, t.dims
                );
                std::process::exit(1);
            }
        };
        tensor_rows.push(serde_json::json!({
            "name": t.name,
            "dims": t.dims,
            "ggml_type": t.ggml_type,
            "numel": numel,
            "bytes": byte_len,
        }));
        // data field ignored by write_to_file_streaming, but fill with empty placeholder
        w.add_tensor(TensorWrite {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ggml_type: t.ggml_type,
            data: TensorData::Raw(Vec::new()),
        });
    }
    let out_p = std::path::Path::new(out_path);
    let inp_p2 = inp_p.to_path_buf();
    let src2 = src.clone();
    let res =
        w.write_to_file_streaming(out_p, move |tw| read_tensor_bytes(&inp_p2, &src2, &tw.name));
    match res {
        Ok(wr) => {
            let out_sha = rusty_engine::patch::sha256_hex_file(out_p).unwrap_or_default();
            let report = serde_json::json!({
                "schema": "gasv.assemble-copy-report.v1",
                "input": inp,
                "output": out_path,
                "n_tensors": wr.n_tensors,
                "n_kv": wr.n_kv,
                "bytes_written": wr.bytes_written,
                "sha256": out_sha,
                "tensors": tensor_rows,
            });
            if let Some(rp) = report_path {
                if let Err(e) = std::fs::write(
                    rp,
                    serde_json::to_string_pretty(&report).unwrap_or_default(),
                ) {
                    eprintln!("rusty assemble-copy: write report {rp}: {e}");
                    std::process::exit(1);
                }
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
            );
        }
        Err(e) => {
            eprintln!("rusty assemble-copy: write {out_path}: {e}");
            std::process::exit(1);
        }
    }
}

/// `rusty heartbeat` — write `target/live/rusty_heartbeat.json` once for the GSV keep-live
/// hub mirror (PH-504). Uptime is 0 from a one-shot CLI; `rusty serve` keeps it current.
fn heartbeat_cmd() -> ! {
    match rusty_engine::hub::write_heartbeat(
        Path::new("target/live"),
        &rusty_engine::hub::Heartbeat::new(0),
    ) {
        Ok(path) => println!(
            "{} — heartbeat -> {}",
            rusty_engine::banner(),
            path.display()
        ),
        Err(e) => {
            eprintln!("rusty heartbeat: {e}");
            std::process::exit(1);
        }
    }
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::build_artifact_report;

    /// GASV-F1: the partial shexp transplant contract must always carry the
    /// honesty fields — never a quality-parity claim.
    #[test]
    fn artifact_contract_is_partial_not_runnable() {
        let r = build_artifact_report(
            "partial-shexp.gguf",
            "partial-shexp-pack",
            false,
            "gsv",
            17,
            512,
            121,
            4096,
            "abc123",
            vec!["f32".into()],
            "tensors.json+chunks",
            "blk.0..4 shexp-only",
            "deadbeef",
        );
        assert_eq!(r["schema"], "gasv.artifact-manifest.v1");
        assert_eq!(r["kind"], "partial-shexp-pack");
        assert_eq!(r["runnable"], false);
        assert_eq!(r["arch"], "gsv");
        assert_eq!(r["seed"], 17);
        assert_eq!(r["tensor_count"], 121);
        assert_eq!(r["bytes"], 4096);
        assert_eq!(r["sha256"], "abc123");
        assert_eq!(r["coverage"], "blk.0..4 shexp-only");
        assert_eq!(r["transplant_report_sha256"], "deadbeef");
        assert_eq!(r["nanojev_role"], "eval-oracle-only");
        assert_eq!(r["no_quality_parity_claim"], true);
    }

    /// The builder can describe a full artifact too, but the honesty fields
    /// stay contract constants.
    #[test]
    fn artifact_contract_honesty_fields_are_constants() {
        let r = build_artifact_report(
            "full.gguf",
            "full",
            true,
            "gsv",
            0,
            0,
            1,
            1,
            "x",
            vec![],
            "",
            "",
            "",
        );
        assert_eq!(r["runnable"], true);
        assert_eq!(r["nanojev_role"], "eval-oracle-only");
        assert_eq!(r["no_quality_parity_claim"], true);
    }
}
