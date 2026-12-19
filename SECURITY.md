# Security — rusty-engine

Honest status as of the 2026-12-18 audit (docs band, `linux-port`). This is
a personal inference engine for a trusted LAN, not a hardened internet
service. Findings are stated without exploit detail; fixes land as their
own bands.

## Posture today

- **No secrets in the tree.** `GSV_EDGE_TOKEN` and any `.env` live only in
  the environment of the machine running `rusty`; `data/` carries only
  `.gitkeep`. The worker sends the edge token as a header to the hub.
- **Dependencies:** deliberately tiny — `memmap2` and `serde_json` at
  runtime. `cargo deny check advisories` is clean (2026-12-18, no
  `deny.toml` in tree yet, default config). `cargo-audit` was not installed
  on the audit box, so RUSTSEC coverage is via cargo-deny's advisory DB.
- **Unsafe:** present and justified — SIMD kernels (`src/kernel.rs`, AVX2/
  SSE2/NEON dispatch behind runtime feature checks), the `memmap2` model
  mapping (`src/loader.rs`, `unsafe fn open` with a documented `# Safety`
  contract: backing file must not be mutated), and the type-erased job
  handle in `src/pool.rs` (SAFETY comments present, `F: Sync` bound).
  Kernel entry points are `unsafe fn` with length preconditions checked by
  safe dispatch wrappers.
- **Listeners:** `rusty serve` is **LAN-first**: it binds `0.0.0.0:8092` by
  default (band 233, PH-507). Since the 2026-12-18 LAN band auth is
  opt-in: `--api-key <key>` / `RUSTY_API_KEY` requires a Bearer
  Authorization header on every route except `GET /health`
  (constant-time compare, `401` otherwise), and a non-loopback bind
  without a key prints a loud `SECURITY WARNING` at startup. Mitigations
  that exist: 1 MiB request cap, `max_tokens` clamped to 512, base64
  image payloads size-capped and fail-closed. `--host 127.0.0.1`
  restores loopback-only.
- **Unwrap/expect:** common in CLI/GGUF-parsing paths; malformed model
  files can panic the process (DoS of itself, no memory unsafety beyond
  the documented mmap contract). Treat GGUF files as trusted input.

## Known weaknesses (accepted for now, fix candidates)

1. **Unauthenticated LAN serve unless a key is set.** Anyone on the LAN
   can spend the box's CPU on inference when `--api-key`/`RUSTY_API_KEY`
   is unset (startup warns). Making the key mandatory on LAN binds, or
   flipping the default to loopback, is an owner decision. Trusted LAN
   only; never port-forward `:8092`.
2. **No read/write timeout on serve connections** and one connection is
   served at a time: a slow or idle client can stall the loop for
   everyone. Add socket timeouts (the hub worker client already sets a
   read timeout).
3. **Plain HTTP everywhere** (serve, hub heartbeat/worker). Fine on a
   trusted LAN; the edge token is observable to a LAN sniffer.
4. **Mmap contract:** if a model file is modified while mapped, behaviour
   is undefined per `memmap2`. Documented at the call site; do not map
   files other processes write to.
5. **No `deny.toml`** — advisory checks run on defaults; pin a config and
   add it to `cargo xtask check`.

## Recommendations

- Socket timeouts on serve connections (auth key landed 2026-12-18), keep caps as-is.
- `deny.toml` + `cargo deny check` in the gate; `cargo-audit` in CI.
- Fuzz-ish regression fixtures for GGUF header parsing (truncated/hostile
  headers should error, not panic).

## Reporting

Personal ecosystem project (MIT, `platinoff/rusty-engine`): report issues
to the owner directly. No bounty, no SLA.
