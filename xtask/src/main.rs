//! `cargo xtask <cmd>` — dev loop for rusty-engine.
//!
//! Subcommands: banner · fmt · clippy · test · check · **gate** · **build-matrix** (B6 `PH-605`).
//! `gate` is the one band gate: fmt `--check` → clippy `-D warnings` → test
//! (the LOC ratchet ≥0.95 rides inside `tests/ui_glue_contracts.rs`) →
//! cargo-deny licenses+bans on both graphs; each step timed, fail-fast,
//! nonzero exit on the first failure.
//! `build-matrix` prints the OS×arch target matrix and, for any cross-compiled artifacts
//! already present under `target/<triple>/release/rusty*`, their SHA-256 (pure `std`, no
//! deps). Band-gated verbs (`dist`) are added later.

use std::process::Command;
use std::time::Instant;

/// One build target: cargo triple, OS, arch, and artifact basename per B6.
pub struct Target {
    pub triple: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    /// `.exe` on Windows, empty elsewhere.
    pub exe: &'static str,
    /// Build notes (toolchain / flags), e.g. Android needs `no-Docker` cargo-ndk.
    pub note: &'static str,
}

/// The B6 build matrix — one portable binary per OS×arch (`exe`/`bin`/`apk`).
pub const TARGETS: &[Target] = &[
    Target {
        triple: "x86_64-pc-windows-gnu",
        os: "windows",
        arch: "x86_64",
        exe: ".exe",
        note: "primary (rust-toolchain pin); + x86_64-pc-windows-msvc",
    },
    Target {
        triple: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        exe: "",
        note: "Pi-class host sibling",
    },
    Target {
        triple: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        exe: "",
        note: "arm64 Linux",
    },
    Target {
        triple: "aarch64-linux-android",
        os: "android",
        arch: "arm64",
        exe: "",
        note: "cargo-ndk/Termux, NO Docker",
    },
];

/// SHA-256 (FIPS 180-4) of `data` as lowercase hex — pure `std`, no dependency.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    // Padding: 0x80, then zeros, then 64-bit big-endian bit length.
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    // Padding above makes `msg.len()` a multiple of the 64-byte block.
    // Index loop, not `chunks_exact(64)`: clippy 1.101 wants `as_chunks`
    // (stable 1.88), which would raise the workspace MSRV past 1.85.
    for start in (0..msg.len()).step_by(64) {
        let chunk = &msg[start..start + 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h = [
            h[0].wrapping_add(a),
            h[1].wrapping_add(b),
            h[2].wrapping_add(c),
            h[3].wrapping_add(d),
            h[4].wrapping_add(e),
            h[5].wrapping_add(f),
            h[6].wrapping_add(g),
            h[7].wrapping_add(hh),
        ];
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{:08x}", word));
    }
    out
}

fn build_matrix(do_build: bool) {
    let installed = installed_targets();
    let host = host_triple();
    println!(
        "rusty-engine build matrix ({} targets){}:",
        TARGETS.len(),
        if do_build { " — BUILD" } else { "" }
    );
    if do_build {
        println!(
            "  host {host}; installed targets: {}",
            if installed.is_empty() {
                "(rustup unavailable)".to_string()
            } else {
                installed.join(", ")
            }
        );
    }
    for t in TARGETS {
        println!(
            "  {:26} {:7} {:8} rusty{}   — {}",
            t.triple, t.os, t.arch, t.exe, t.note
        );
        let artifact = format!("target/{}/release/rusty{}", t.triple, t.exe);
        if do_build && !build_one(t, &host, &installed) {
            continue;
        }
        match std::fs::read(&artifact) {
            Ok(bytes) => println!("    sha256 {}  ({} bytes)", sha256_hex(&bytes), bytes.len()),
            Err(_) => println!("    (not built yet: {artifact})"),
        }
    }
}

/// Build one matrix target (`--bin rusty`). Returns `false` when skipped, so the caller
/// omits the artifact line. Never aborts the whole matrix — a missing cross-linker is a
/// skip, not a fatal error (Android/msvc toolchains are external on this box).
fn build_one(t: &Target, host: &str, installed: &[String]) -> bool {
    let is_host = t.triple == host;
    if !is_host && !installed.iter().any(|x| x == t.triple) {
        println!(
            "    skipped: target not installed (rustup target add {})",
            t.triple
        );
        return false;
    }
    println!(
        "    building… (cargo build --release --target {})",
        t.triple
    );
    let ok = run_status(
        "cargo",
        &["build", "--release", "--target", t.triple, "--bin", "rusty"],
    );
    if !ok {
        println!(
            "    skipped: link/build failed (needs {})",
            if t.triple.contains("android") {
                "Android NDK / cargo-ndk"
            } else if t.triple.contains("msvc") {
                "MSVC link.exe"
            } else {
                "a cross linker"
            }
        );
    }
    ok
}

/// `rustup target list --installed` (empty when rustup is unavailable).
fn installed_targets() -> Vec<String> {
    capture("rustup", &["target", "list", "--installed"])
        .map(|s| {
            s.lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// `rustc -vV` → the `host: <triple>` line.
fn host_triple() -> String {
    capture("rustc", &["-vV"])
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("host: ").map(|h| h.trim().to_string()))
        })
        .unwrap_or_default()
}

fn capture(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

/// Clippy invocation shared by the `clippy`/`check` verbs and the gate.
/// `--workspace` is load-bearing: without it clippy checks only the root
/// package and xtask itself rots unchecked (clippy 1.101 found 2 errors
/// here that the root-only gate never saw). Pinned by contract test.
const CLIPPY_ARGS: &[&str] = &[
    "clippy",
    "--all-targets",
    "--workspace",
    "--",
    "-D",
    "warnings",
];

fn run_status(prog: &str, args: &[&str]) -> bool {
    Command::new(prog)
        .args(args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn main() {
    // `cargo xtask <cmd>` = `cargo run --package xtask -- <cmd>`, so the binary gets
    // argv = [exe, <cmd>, ...]; skip only the program name.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("banner");
    match cmd {
        "banner" => {
            println!(
                "rusty-engine xtask: banner | fmt | clippy | test | check | gate | build-matrix [--build]"
            )
        }
        "fmt" => run("cargo", &["fmt", "--all"]),
        "clippy" => run("cargo", CLIPPY_ARGS),
        "test" => run("cargo", &["test"]),
        "check" => {
            run("cargo", &["fmt", "--all"]);
            run("cargo", CLIPPY_ARGS);
            run("cargo", &["test"]);
        }
        "gate" => {
            if !gate() {
                std::process::exit(1);
            }
        }
        "build-matrix" => build_matrix(args.iter().any(|a| a == "--build")),
        other => {
            eprintln!("unknown xtask command: {other}");
            std::process::exit(2);
        }
    }
}

/// The band gate (canon order), fail-fast with per-step timings so the
/// summary shows where the minutes go on weak hardware. The Rust-ratio
/// ratchet is not a separate step here: it lives in
/// `tests/ui_glue_contracts.rs` and runs inside the test step.
fn gate() -> bool {
    fn sh(args: &[&str]) -> bool {
        println!("$ cargo {}", args.join(" "));
        run_status("cargo", args)
    }
    type GateStep = (&'static str, fn() -> bool);
    let steps: [GateStep; 4] = [
        ("fmt", || sh(&["fmt", "--all", "--", "--check"])),
        ("clippy", || sh(CLIPPY_ARGS)),
        ("test", || sh(&["test", "--workspace"])),
        ("deny", deny),
    ];
    let total = Instant::now();
    for (name, step) in steps {
        let started = Instant::now();
        let ok = step();
        println!(
            "gate: {name:<6} {} {:.2}s",
            if ok { "PASS" } else { "FAIL" },
            started.elapsed().as_secs_f64()
        );
        if !ok {
            println!(
                "gate: FAIL at {name} (total {:.2}s)",
                total.elapsed().as_secs_f64()
            );
            return false;
        }
    }
    println!("gate: PASS (total {:.2}s)", total.elapsed().as_secs_f64());
    true
}

/// Pinned cargo-deny version (T8): deny.toml advisories scope is written
/// against 0.22.3 semantics; other versions still run, but the gate says
/// so out loud instead of silently checking with different defaults.
const CARGO_DENY_PIN: &str = "0.22.3";

/// Installed cargo-deny version string (`cargo-deny 0.22.3` -> `0.22.3`).
fn deny_version() -> Option<String> {
    let out = Command::new("cargo")
        .args(["deny", "--version"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .last()
        .map(str::to_string)
}

/// cargo-deny licenses+bans per shipping graph (deny.toml `[graph]`).
/// A missing cargo-deny is a loud SKIP, not a failure: the tool is an
/// owner-box install decision, and the gate must stay runnable without it.
/// When present, its verdict is hard; a version other than the pin only
/// warns, it does not fail the gate.
fn deny() -> bool {
    let Some(version) = deny_version() else {
        println!("gate: deny SKIP (cargo-deny not installed; owner decision)");
        return true;
    };
    if version == CARGO_DENY_PIN {
        println!("gate: cargo-deny {version} (pinned)");
    } else {
        println!(
            "gate: cargo-deny {version} WARNING (pin is {CARGO_DENY_PIN}; \
             advisories scope semantics may differ)"
        );
    }
    ["x86_64-pc-windows-gnu", "x86_64-unknown-linux-gnu"]
        .iter()
        .all(|target| {
            println!("$ cargo deny --target {target} check licenses bans");
            run_status(
                "cargo",
                &["deny", "--target", target, "check", "licenses", "bans"],
            )
        })
}

fn run(prog: &str, args: &[&str]) {
    let status = Command::new(prog)
        .args(args)
        .status()
        .expect("failed to spawn cargo");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        // Empty input.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // "abc".
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq" (56 bytes → 2 blocks).
        // Value cross-checked with `certutil -hashfile ... SHA256`.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn matrix_covers_required_os_arches() {
        let triples: Vec<&str> = TARGETS.iter().map(|t| t.triple).collect();
        assert!(triples.contains(&"x86_64-pc-windows-gnu"));
        assert!(triples.contains(&"x86_64-unknown-linux-gnu"));
        assert!(triples.contains(&"aarch64-unknown-linux-gnu"));
        assert!(triples.contains(&"aarch64-linux-android"));
        assert_eq!(TARGETS.iter().filter(|t| t.os == "android").count(), 1);
    }

    #[test]
    fn capture_missing_program_is_none() {
        assert!(capture("definitely-not-a-real-program-rusty-xyz", &[]).is_none());
    }

    /// xtask-clippy contract: the gate's clippy step must cover the whole
    /// workspace, xtask included — root-only clippy let 2 clippy 1.101
    /// errors in this file ship unseen.
    #[test]
    fn clippy_args_cover_workspace() {
        assert!(
            super::CLIPPY_ARGS.contains(&"--workspace"),
            "clippy must run with --workspace, got {:?}",
            super::CLIPPY_ARGS
        );
        assert!(super::CLIPPY_ARGS.contains(&"--all-targets"));
    }

    /// T8 contract: cargo-deny 0.22.0 narrowed the `unmaintained` default
    /// from `all` to `workspace` and added `unsound` defaulting to
    /// `workspace`. deny.toml must pin both scopes explicitly so a tool
    /// upgrade can never silently shrink advisory visibility again.
    #[test]
    fn deny_toml_pins_advisory_scope_all() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("deny.toml");
        let raw = std::fs::read_to_string(&path).expect("deny.toml readable");
        assert!(
            raw.contains("unmaintained = \"all\""),
            "deny.toml must pin advisories.unmaintained = \"all\" explicitly"
        );
        assert!(
            raw.contains("unsound = \"all\""),
            "deny.toml must pin advisories.unsound = \"all\" explicitly"
        );
        assert!(
            raw.contains(super::CARGO_DENY_PIN),
            "deny.toml must record the cargo-deny pin {}",
            super::CARGO_DENY_PIN
        );
    }
}
