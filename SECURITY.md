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
  runtime. `cargo deny check advisories` is clean (2026-12-18 audit);
  since the 2026-12-18 dep-health band a pinned `deny.toml` (licenses +
  bans, openssl banned) runs in `cargo xtask gate` on both graphs.
  `cargo-audit` was not installed on the audit box, so RUSTSEC coverage is
  via cargo-deny's advisory DB.
- **T8 cargo-deny pin (2026-12-28):** tool pinned to cargo-deny **0.22.3**
  in `deny.toml`; `advisories.unmaintained = "all"` and
  `advisories.unsound = "all"` are now explicit, because 0.22.0 narrowed
  the `unmaintained` default `all` → `workspace` and added `unsound`
  defaulting to `workspace` (an empty `[advisories]` would silently stop
  reporting transitive findings). Measured with cargo-deny 0.22.3 on both
  graphs (`x86_64-pc-windows-gnu`, `x86_64-unknown-linux-gnu`) before and
  after the pin: `advisories ok` both times — 0 unmaintained, 0 unsound,
  0 vulnerability, 0 yanked; `licenses ok, bans ok` both times (only the
  pre-existing unmatched-allowance warnings). No `ignore` entries added,
  policy not weakened. The gate deny step still keys on licenses/bans
  only; it now prints the installed cargo-deny version against the
  0.22.3 pin (warn-only on mismatch), and the xtask contract test
  `deny_toml_pins_advisory_scope_all` pins the scope in `deny.toml`.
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
  image payloads size-capped and fail-closed, and (2026-12-19) socket
  timeouts on every accepted connection — 30 s read idle, 120 s total
  request-read deadline, 30 s write idle — so a slow or idle client cannot
  hold the one-at-a-time serve loop. `--host 127.0.0.1`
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
2. ~~**No read/write timeout on serve connections**~~ **Fixed
   2026-12-19:** read/write socket timeouts plus a total request-read
   deadline (see Listeners above), with idle-client and slow-drip
   regression tests. One connection is still served at a time by design
   (single-model inference), so a legitimate long generation still queues
   everyone behind it.
3. **Plain HTTP everywhere** (serve, hub heartbeat/worker). Fine on a
   trusted LAN; the edge token is observable to a LAN sniffer.
4. **Mmap contract:** if a model file is modified while mapped, behaviour
   is undefined per `memmap2`. Documented at the call site; do not map
   files other processes write to.
5. ~~**No `deny.toml`**~~ **Fixed 2026-12-18:** pinned `deny.toml`
   (licenses + bans) runs in `cargo xtask gate`; advisory checks remain a
   manual/radar step, not a gate step.

## Recommendations

- `cargo-audit` in CI (socket timeouts landed 2026-12-19, `deny.toml`
  in the gate since 2026-12-18).
- Fuzz-ish regression fixtures for GGUF header parsing (truncated/hostile
  headers should error, not panic).

## Reporting

Personal ecosystem project (MIT, `platinoff/rusty-engine`): report issues
to the owner directly. No bounty, no SLA.

**T3 update — 2026-12-29:** `.config/nextest.toml` pins
`nextest-version = "0.9.150"`, the security floor for cargo-nextest
(RUSTSEC-2026-0412 / GHSA-vc25-qg58-w57c: 0.9.125..=0.9.149 allow
arbitrary code execution via a malicious portable recording under the
experimental record feature; fixed in 0.9.150). Older nextest refuses
to run in this repo (exit 92). The floor only moves up. sccache, if
used, must be 0.23.0+ (GHSA-cq5h-xgh7-v798 / GHSA-gr75-9mh4-3p26,
sccache-dist path traversal, fixed in 0.23.0; dist not enabled before
upgrade); sccache is not installed or configured by this repo.
