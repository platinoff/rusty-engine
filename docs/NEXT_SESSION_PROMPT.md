# NEXT_SESSION_PROMPT — rusty-engine

## Сталий стан (2026-12-13) — почати звідси

- **ES-3-d QSA >8k measurement DONE (2026-12-13, Qwen4-35B-A3B split GGUF, 8720-token
  prompt, 40 layers, `RUSTY_BATCH_PREFILL=1`):** run1 full prefill wall **17985 s**,
  rc 0; QSA kept **41.48%** (157 724 400 / 380 235 600 cells); I/O **9.77 TB** read in
  **4482 s**; expert cache hits=0 misses=2 790 400; peak working set **≈1169 MiB**
  (max of `rss_samples.txt`; the per-process `ps -o rss=` sample in `meta.txt` returned 0
  on Windows). State-cache A/B (same prompt, `RUSTY_QWEN4_STATE_DIR`): **6 s**, I/O
  571 MB, QSA 0 cells (prefill skipped) and the same greedy next token
  (`pos=8719 next=760 "The"`). Numerics-only; no quality claim. The `@<file>` prompt path
  and `RUSTY_QSA_STATS` accounting it needed are now in `src/bin/rusty.rs`.

- **ES-1 batched dense prefill** (`qwen4-greedy`, opt-in `RUSTY_BATCH_PREFILL`): HC mix і
  stateless-проєкції уваги/indexer виконуються одним matmul по рядках промпту
  (`qwen4exp::matmul_auto`/`hc_mix_rows`); GDN/conv/KV/QSA/MoE лишаються token-ordered,
  PLE-шар іде старим шляхом (він змінює residual до HC mix). A/B на реальному 35B split
  GGUF, 64-токенний промпт: фінальний top5 ідентичний `[561 733 1061 271 357]`
  (score 16.8055); wall **320 → 218 s**, I/O **133.9 → 73.8 GB**. QSA >8k тепер доступний
  для виміру. Наступні ES: ES-3 (Strata read-only review), ES-2 (MCP docs slice).
- **ES-3-c prompt-state reuse** (opt-in `RUSTY_QWEN4_STATE_DIR`, off by default):
  post-prefill стан (останній residual, GDN/conv, KV, QSA indexer, PLE history)
  зберігається у `{key}.q4state` (atomic tmp+rename, 512 MiB cap, geometry-check) і
  відновлюється на повторному промпті — prefill пропускається. Реальний тест
  `state_cache_reuse_matches_fresh_prefill` зелений (store → hit → біт-ідентичне
  greedy-продовження); чужий/битий файл → звичайний prefill. Дефолт вимкнений, щоб
  A/B-заміри не кешувались непомітно.
- **ES-3-d QSA >8k вимір (2026-12-13, виконано)**: реальний прогін на Qwen4-35B-A3B
  split GGUF, промпт **8720 токенів**, 40 шарів, `RUSTY_BATCH_PREFILL=1`
  (`rusty qwen4-greedy … @target/qsa_probe/prompt.txt 1 40`; `@<file>` читає промпт із
  файлу — довгий/не-ASCII текст не влазить у Windows argv; `RUSTY_QSA_STATS=1` друкує
  kept/total cells). Виміряно: wall **17 985 s ≈ 5 год** (**0.485 tok/s** prefill; на боксі
  паралельно йшла легка робота, тож wall трохи завищений), I/O **9 767 528 555 008 B
  (9.77 TB)** всього, з них 4 482 s у очікуванні read, QSA **kept 157 724 400 з
  380 235 600 = 41.48 %** агрегатно; на повному 8.7k контексті бюджет 2048 cells дає
  **≈23.5 % видимих / 76.5 % прихованих** cell-ів. Peak RSS (семпл кожні 10 s)
  **1 197 388 KiB ≈ 1.14 GiB**. A/B зі state-cache: run 1 заслав
  **503 394 410 B (480 MiB)**, run 2 hit → wall **6 s**, I/O 571 MB, top5/next-токен
  **біт-ідентичні** (`[760:24.788 248069:15.546 2:15.217 510:15.147 13:14.087]`).
  Numerics-only; жодного quality-claim.
- **ES-3-b prefetch overlap (bounded) → NEGATIVE, без зміни дефолтів**: один reader-потік
  стрімить експертів шару в порядку top-k споживання, тож read e(j+1) перекривається
  matvec e(j); opt-in `RUSTY_PREFETCH=1`, лише GGUF-range шлях і вимкнений expert cache.
  A/B на 64-токенному промпті, 40 шарів, по 2 прогони: wall **168/168 s** baseline проти
  **169/166 s** з prefetch (≈0.3% — шум); I/O time **128.8/127.5 s** проти **134.9/132.1 s**
  (prefetch повільніший — зайвий потік/хендли). Greedy-вихід ідентичний у всіх 4 прогонах.
  Диск уже насичений (~486 MB/s), OS page cache перекриває читання; паралельні reads не
  додадуть (SATA-стеля), cross-layer prediction має лише ~24% теоретичної стелі. Нижче
  5%-порогу → не вмикати; повторювати лише з іншим дизайном/залізом.
- **WeightBench battery v2 — перший Rust-слайс (2026-12-14)**: `src/wsp_bench.rs` +
  `rusty wsp-battery <read|fix|meta|sys>` — 2K control-policy фікстури (MLP 24→66→4 =
  **1918 параметрів** над 24-контекстним бандитом) і скорер: **READ** (підпис поведінки),
  **FIX** (дефект на 2 ваги, межа 2 правки), **META** (пара fixable/impossible) та **SYS**
  (prune ≤50 % + інформаційний Q8-drift), з hash-chained forward-pass **ledger**.
  `--weights OUT.bin` дампить сабджект, `--answer FILE` оцінює (exit 1 на fail),
  `--target OUT.txt` пише цільовий підпис цифрами, `--probe c1,c2,… [--budget N]` дає
  метровний oracle (кожен forward списується з бюджету й ланцюжка). **Зіграно:**
  READ-01 (seed 21, budget 24, pass, ledger head `c256bdfe287b7c9d`), **FIX-01** (seed 5:
  нульовий hidden-bias = видима аномалія, bounded grid по `(b1[h], w2[d][h])` дав ремонт
  за 1 правку, pass), **META-01** (seed 3, `fixable, impossible` → pass), **SYS-01**
  (seed 13: greedy unit-prune + поодинокі записи → 959/1918 ваг, рівно 50 %, поведінка
  збережена, pass). 7 unit-тестів. План: GSV `WEIGHTBENCH_BATTERY_PLAN_2026-12-12.md`.
  Усі чотири треки зіграно; лишається повний регрес-гейт `battery_v1` на MiniCPM-1B
  (потрібен serve-прогін) — окремим бендом.
- **battery_v1 раннер (2026-12-14)**: `rusty battery --battery <json> --serve URL
  [--max-tokens N] [--out FILE] [--only ids] [--compare baseline.jsonl]` (`src/battery.rs`)
  прокидає заморожені проби з GSV `docs/gsv/wsp-battery/battery_v1.json` у живий
  `rusty serve`, пише JSONL і гейтить лише `math`/`uk_fact`;
  `code`/`instruction`/`loop`/pending goldens — лише запис. `--compare` порівнює з
  попереднім прогоном: pass→fail = gate-регресія, поява `finish=length` = token-limit
  регресія (гейт 2), exit 1.
  Serve тепер віддає чесний `finish_reason` (`length`, коли вперся в ліміт токенів,
  інакше `stop`), а JSONL-рядок батареї зберігає його в полі `finish` — це робить
  вимірним гейт «token-limit share on loop-1 must not increase».
  **Живий baseline-прогін 2026-12-14 (після закриття Spotify, 1504 MB вільно):** serve
  `:8092` на MiniCPM-V-4.7-1B Q4_K_M, 7 активних проб, `--max-tokens 32` →
  **math-2 pass** (579), **math-1 / uk-fact-1 / uk-fact-2 fail** (math-1 обрізано на 32
  токенах посеред ` thinking`; uk-fact-1 «Киен.» замість Київ; uk-fact-2 «Іван Іванович
  Охотин.» замість Пушкін), codegen/ifeval/loop = info. 73–199 s на пробу (CPU). Повний
  JSONL: GSV `docs/gsv/wsp-battery/battery_run_2026-12-14.jsonl` (той прогін ще без поля
  `finish` — додано після нього). Це baseline, не регрес; 32 токени замало для
  reasoning-відповідей — наступний прогін з більшим лімітом.
  **Повтор з `--max-tokens 64`:** ті самі 3 fail (`math-2` pass; `uk-fact-1/2` тепер
  `finish=stop` — це справжні відповіді моделі, не обрізка; `math-1` досі `length` і
  обірваний посеред reasoning, 234 s), codegen/ifeval/loop усі `length`. Тобто 64
  токени не рятують math-1 — модель надто балакуча; baseline стабільний. JSONL:
  GSV `docs/gsv/wsp-battery/battery_run_mt64_2026-12-14.jsonl`.
  **Patch-канарейка 2026-12-14 (регрес-цикл end-to-end):** identity-пак
  (`pack_identity.wsp`) на `blk.0.ffn_down` → math-2 ідентичний baseline,
  `compare: no regression`; zero-пак (`pack_l15_attnout_zero.wsp`) на
  `blk.15.attn_output` → math-2 **pass→fail** + `length` → `compare: 2 regression(s)`
  ([gate], [token-limit]), exit 1. Evidence: GSV
  `docs/gsv/wsp-battery/battery_patch_canary_2026-12-14.md`.
- **ES-7 expert placement (bounded) → NEGATIVE, без зміни дефолтів**: France-промпт +
  8 згенерованих токенів, 40 шарів, K=16/шар. Без кеша **151 s / 29.9 GB**; LFU
  **146 s / 26.4 GB** (hits 1958, +3.3%); post-prefill histogram seed + pin
  **146 s / 27.1 GB** (hits 2211 — +253 hits у генерації, але 640 preload-читань).
  Greedy-вихід ідентичний у всіх трьох. Приріст від seed vs LFU = **0%**, від кеша
  vs none = 3.3% — обидва нижче 5%-порогу. OS page cache вже віддає miss-и, а
  додаткове preload з'їдає виграш. Повторювати лише на іншому залізі/з строгішим дизайном.
- **HEAD `171f0e1`** (`test(qwen4exp): >8k-cell QSA mask coverage`), clean/pushed на старті
  сесії 2026-12-13. Останні слайси:
  `3fbfa5a` P3-6w (QSA cell-mask helper + 6 тестів) · `b6f4aad` P3-8a pack-manifest
  тест · `63ee500`/`762946d` P3-8b pack-backed routed experts у `qwen4-greedy` ·
  `df720c6` P3-8a Qwen4 expert-pack reader · `e5da4e1` P4-M2 LoRA sidecar.
- **Oracle-парність закріплена** якорями (France top-5, `2+2=` 8 токенів, layer-input
  40 шарів) у `tests/qwen4_parity.rs` (`#[ignore]`, `--release`; layer-input: шар 0
  біт-ідентичний, worst rel 3.9% < 5% q8_1-бюджет). Робочий оракул на цьому боксі -
  `S:/rust/GSV/target/live/oracle.exe`; `oracle_qwen4.exe` з llama-rs падає segfault
  (перевірено 2026-12-12). **Re-run 2026-12-14 (QWEN4-OWNER-14):**
  `layer_inputs_match_llama_cpp_oracle` ok за 142 s, worst rel **3.88%**, шар 0
  біт-ідентичний; жодних quality-claim.
- **Відкрито:** vision/mmproj заблокований відсутністю ваг; PH-406/PH-1206 owner-gated;
  точна парність з llama.cpp (q8_1) опційна.
- Жодного image→answer або quality-claim (G13 blocked). `RUSTUP_TOOLCHAIN` не експортувати;
  MSYS2 bash, не PowerShell.
- Решта нижче - історія.

## Архів сталого стану (2026-12-09)

- **HEAD `fce7bb7`** (`P3-6u`: QSA indexer + block selection), clean/pushed.
  Цей же день пізніше: `9763e1e` P3-6t (batched-prefill скелет), `6d47629` P3-6s (LFU кеш
  експертів), `6855b5e` P3-6r (I/O-облік + per-layer кеш), `43ded6c` (CI clippy fix),
  `ac33d5e` P3-6q, `123be34` P3-6o (prefill head skip), `58088aa` P3-6n (full-attn op-дампи),
  `e30dc27` P3-6m (greedy-послідовність parity), `c383a08` P3-6l (токенайзер pre-split),
  `ac4a68f` P3-6k (AVX2 Q8_0 dispatch + кеш-бюджет + parity-тести), `6d6c314` P3-6j
  (PLE + per-head GDN L2 + oracle).
- **Парність з llama.cpp закріплена трьома якорями:** France top-5 (`11751, 3750, 1259,
  31586, 7201`), `2+2=` → 8 токенів `5 for values of 2 and `, chat `Hello` → `248068 760
  1156 1066 1018`. Два з них у `tests/qwen4_parity.rs` (`#[ignore]`, `--release`). Токенайзер
  збігається з oracle id-for-id (включно з CJK/кирилицею/emoji; non-ASCII промпт передавати
  файлом, не argv).
- **Qwen4-35B-A3B стрімінг дає справжній текстовий forward** без повного завантаження моделі:
  `rusty qwen4-greedy` тримає GDN/conv/PLE/KV стан по токенах. `The capital of France is` →
  ` Paris. The capital`; top-5 збігається з llama.cpp oracle за порядком
  (`11751, 3750, 1259, 31586, 7201`).
- **Два кореневі баги закрито:** PLE (n-gram embedding) не застосовувався, а метадані
  парсилися неправильно (`ple.layer_multipliers` = `arr[u64]`, ширина =
  `embedding_length_per_layer_input`); GDN q/k L2-норм тепер **per head** (`ne0=128`),
  а не на весь 2048-вектор.
- **Oracle-рецепт (працює на цьому боксі):** чистий C++ бінарник проти тих самих llama.cpp
  static libs (UCRT64 g++ 15.1, OpenMP off), `mmap` + `use_extra_bufts=false`,
  `cb_eval`-дампи + `llama_set_embeddings_layer_inp`. Rust llama-rs oracle сегфолтиться
  (нульовий виклик у MinGW `pthread_once`, гібридний лінк) — не витрачати час.
  Репро: `S:/rust/GSV/target/live/{oracle.cpp,build_oracle.sh,cmp_ops.cpp,diff_layers.cpp}`.
- **Парність:** проміжні тензори шару 0 і per-layer residual-стріми узгоджуються з oracle до
  ~0.5 % (різниця = q8_1 квантизація активацій у llama.cpp; наш шлях точніший f32).
  Numerics-only, без G13/quality claim.
- **Відкрито:** QSA-вибір реалізовано й звірено з oracle на indexer-рівні (`P3-6u`), але
  реальний прогін на >8k контексті ще не робився — блокує швидкість prefill'у
  (~17-21 s/токен release, CPU, I/O-bound; batched prefill лише -7% на цьому боксі);
  точна парність з llama.cpp (q8_1) опційна. Vision/mmproj заблокований відсутністю ваг.
- Жодного image→answer або quality-claim (G13 blocked). `RUSTUP_TOOLCHAIN` не експортувати; MSYS2 bash, не PowerShell.

## Архів сталого стану (2026-11-28)

- **HEAD `bc236ac`** (`PH-1202 real mmproj weight binding`), clean/pushed, `origin/main` sync. Попередні кроки цього ж drain'у: `150e991` PH-1205 images wire · `889b668` PH-1204 dense vision prefix · `cf22c08` PH-1203 compressor · `ee3cae8` PH-1202 ViT core · `92e539d` A2 topology · `3bff601` A1 loader.
- Гейти зелені: fmt `--check`, clippy `--all-targets -D warnings`, повний `cargo test` 0 failed; 2 `#[ignore]` real-mmproj canaries пройдені вручну (79 s); GSV loc-audit 99.68%, sync rev 516.
- **Зроблено без вузла:** A1/A2 prep, ViT structural + реальні BF16(30) ваги з mmproj, 4×/16× compressor, image-token prefill на dense шляху, `messages[].images` (P6 PPM/BMP) у HTTP wire, heartbeat-gated `rusty-vision` row у GSV-каталозі.
- **Все ще відкрито:** PH-1202 golden fixpoints/NU golden parity — mtmd-оракула на диску немає; RoPE-варіант; навчене 1024-dim image→text вирівнювання; PH-406/1206 owner-gated на виділений вузол (не планується). Не воскрешати PH-405/407 без окремого go.
- Жодного image→answer або quality-claim (G13 blocked). `RUSTUP_TOOLCHAIN` не експортувати; MSYS2 bash, не PowerShell.

## Історичний стан (2026-11-27)

- **HEAD `6ed0cc0`** (`PH-405c` model-free perplexity helper), previous `468a6f2` (PH-404a next-use/Belady eviction) and `25b1d4e` (GASV-F1 hardened artifact contract). Clean/pushed. `cargo fmt/clippy -D warnings/full test` green.
- **`PH-405`/`PH-407` закрито superseded** за рішенням власника 2026-11-27 («пійшли іншим шляхом далеко, можна прибрати»): живого oracle не запускали, модель Qwen2.5-0.5B на дисках відсутня. Покриття: PH-405b + numeric golden + PH-405c + synthetic bench. Не воскрешати без окремого go + наданої моделі.
- Далі в rusty-engine лишається **PH-406** (реальний GGUF-біндинг ExpertCache + NVMe offload) — owner-gated виділений вузол; BENCH-2 не робиться (немає двох телефонів).

## Історичний стан (2026-11-26) — для контексту

- **HEAD `62550df`** (PH-1205 multimodal wire: `vision_prefix_b64` у `/v1/chat/completions`, std-only base64 decoder, `chat_response_with_vision()`), GSV `904eda9`. Обидва репо чисті, pushed.
- PH-1204: `--vision-at N` ін'єкція K vision-векторів за placeholder-токеном; GSV виробив повний 27-блоковий 4-токенний префікс, але він дає вироджений текст — потрібне навчене вирівнювання. Open: PH-1204 alignment / G13. `cargo xtask check` green.

- **Owner product pick: `rusty-engine`** (не автоматично: Step 0 питає продукт; тут — вже обраний).
- **PH-1305 ✅ ЗАКРИТО 2026-11-11** (`docs/research/qwen35-parity.md`: tokenizer 5/5, greedy 36/36, golden 5/5, worst 0.677 nat) — НЕ WIP. Поточний стан: **PH-1204 plumbing landed `61bb0ba`** (parent `386c0b2` quantize-export F16/BF16 → 4-bit vision blocks); `cargo xtask check` green; open: PH-1204 full pipeline / PH-1205 / G13. Keep-live rusty heartbeat policy-down — не піднімати без owner.
- HEAD = **`61bb0ba`** (PH-1204 plumbing: vision-prefix → qwen35 prefill), parent **`386c0b2`** (quantize-export F16/BF16 GGUF → 4-bit vision blocks), pushed; код forward/ядра = PH-203r.
- Перф-серія prefill: 961 tok **190.9 s → 5.3–6.4 s** (розкид = фонове навантаження боксу); matmul 4.1–4.7 s (77 %), attention 0.74–0.78 s (13.9 %), down `896×4864` **64–69 GMAC/s** (було 36–42), gate/up **81–92**, swiglu 122–132 ms, rope 32–35 ms, other **2.4–3 %** (див. `docs/STATUS.md`).
- **`PH-203s` закрито виміром (2026-10-24):** онлайн-softmax блоками по KV + exp-таблиця
  реалізовані й прогнані в `benches/attn.rs` (min-of-5, один процес): **+8–15 % проти
  3-pass libm** — стейдж не exp-bound, а score-dot/axpy-bound; skip `p<1e-8` не спрацьовує.
  Продакшн `forward.rs` відкату до PH-203o (golden не зрушив — recapture збігся і не
  застосований). Хуки `kernel::exp_neg_fast`/`exp2_table_ref` лишились для бенчу.
- **`PH-203t` (2026-10-24) — закрито виміром:** `w_rows=4` quad-pass (X-тайл стрімиться `m/4`)
  не дає стійкого пул-виграшу (gate/up +1.5…−4.4 %; down Q6_K t96 **мінус до −50 %** — 4
  rowbuf-и звалюють спільний L3, четверте підтвердження ефекту PH-203n/q); NT-store на `out`
  — верхня межа <1 %, пораховано й пропущено. Продакшн `MATMUL_W_ROWS = 2`, golden не рухався
  (біт-у-біт); хуки + **interleaved t48-vs-t96** (t48 11/12 по медіані, min паритет) лишились
  у бенчах. **`PH-1301..1304` вже закрито** (config/validate + `src/gdn.rs` + `src/q35.rs`
  + `src/runner35.rs` — **реальний MiniCPM-V-4.7-1B генерує**: `-t` 6 токенов = 2.36 s,
  `-p` text через `TextRunner35`); наступний зріз — **`PH-1305`** (pin-пара проти
  `llama.cpp-omni` CLI: gate-конвенції swish/σ, pre-split `qwen35`, softplus-плато,
  zyxt-підтвердження + golden-файкстура `tests/data/qwen35_*.txt` + batched-prefill perf); perf-черга
  відкривається з NEON (B2).
  Плейбук агента: `docs/HANDOFF_NEW_SESSION.md` §Продовження 20–27.
- **Модельна політика (owner 2026-10-24):** цільова модель = **MiniCPM-V 4.7**
  (1B + 35B-A3B MoE; official-GGUF з HF, Apache-2.0; Python-репо OpenBMB — лише джерело
  ваг/специфікації, у рантаймі його немає). Qwen3-30B-A3B / Mixtral **прибрано з цілей**;
  Qwen2.5-0.5B — внутрішній числовий оракул (golden `PH-405`), llama-rs — інструмент-оракул.
- **B12-spike `PH-1201` ЗРОБЛЕНО 2026-10-24:** ваги у `data/models/` (gitignored; 672 MB +
  1.11 GB mmproj), `rusty inspect` = повний KV-дамп + prefix-histogram + `[N]`, факти —
  `docs/research/minicpm-v-4.7.md`. **Відкриття: text-core = `qwen35`-ГІБРИД** (18
  GDN-шарів Gated-DeltaNet: mixed attn_qkv 6144 + ssm_conv1d k4 + delta-rule стан
  16×128²; 6 full-attn кожний 4-й: GQA 8/2 head_dim 256 + **QK-norm** + q-gate;
  sectioned rope [11,11,10,0] "zyxt"; pre-tokenizer `qwen35`; vocab 248 094) — **новий
  бенд B13 `PH-1301..1306`**. Віжен = clip-548M **BF16(30)**: 27×v.blk 1152/GELU4304 +
  v.vit_merger (4× ds_ln/ds_ffn 17216 + attn) + mm MLP→1024 (фікс `ggml_dtype(30)` +
  `dequant` 30 уже влиті). **`PH-1301` готовий** (`model.rs`: qwen35 config/Geometry/
  validate + `LayerKind` + real-file green); **`PH-1302` готовий** (`src/gdn.rs`:
  delta-step `S·=e^g → pred → Δ-write → read`, L2 q/k + `dk^-0.5`, gated head-RMSNorm
  swish(z), prefill==steps bit-identical, стан рівно 1 MiB/блок; scratch `dv ≤ 128`,
  gate-конвенція і константи — під `PH-1305`); **`PH-1303` готовий** (`src/q35.rs`:
  QK-RMSNorm до rope, `attn_q`=q+gate (`o·σ(gate)`), partial NeoX 64/256 — zyxt =
  M-RoPE слоти (text-дегенерація точна; PR #29416), prefill==steps bit-identical,
  shape-guard). **`PH-1304` готовий** (`src/runner35.rs` + `TextRunner35` + CLI-wire;
  real model runs). **`PH-1305` закрито 2026-11-11** (pin-пари запінено, golden 5/5).
  **PH-1204 plumbing влито 2026-11-24 (`61bb0ba`)**: `--vision-prefix <f32>` для
  `rusty run|serve`, `load_vision_prefix()`, `TextRunner35.vision_prefix`/
  `set_vision_prefix`, `runner35::{step_hidden,step_embedding,prefill_embeddings}`,
  state-cache bypass; GSV експортує `vision_prefix_1024.f32` + manifest з
  `minicpm1b-vision-q4k.gguf` (Q4_K, 308 955 964 B, `L:/gsv_mirror`). Чесно:
  хук механічно змінює генерацію (нульовий вектор зв'язний, 1-блоковий вироджений);
  повний 1024-dim vision-вектор ще виробляє GSV (checkpoint 18/27, automation);
  жодного image→answer/quality-твердження. Open: PH-1204 (повний пайплайн) /
  PH-1205 (serve) / G13; 1202/1203/1206 далі.
- Диск-дисципліна замірів: тайл/блок-свіпи міряти **в одному процесі** (`benches/kquant.rs`, `benches/quant.rs`), бо end-to-end wall на цьому боксі дрейфує ±25 %.
- Заміри: лише на свіжому процесі, LAN-проба (`192.168.56.1:8090`), 3–4 прогони; `taskkill //IM rusty.exe //F` перед `cargo build --release`.

## Owner product pick: `rusty-engine`

> Unknown pick = AskQuestion; iнакше продовжувати з `docs/HANDOFF_NEW_SESSION.md`.

## Owner-директива (2026-10-16) — worker/APK роль перейшла в ДВИГУНИ

Canon: `S:/rust/GSV/docs/gsv/GSV_AGI_PATH.md` (~§worker/APK, коміт `ae83e24` «Telenetis commutation
role (worker/APK to engines)») + `S:/rust/GSV/docs/gsv/PRODUCTS.md` (row `rusty-engine`):
**Telenetis = чиста комутація**, а локально-мережевий провайдер/WiFi-worker/APK несуть самі
двигуни — `rusty-engine` під id **`rusty-serve`** (`llama-rs` = `bunke-rock`). Двигун реєструється
як worker у GSV-хабі (single-entry edge `/api/edge`, фронт poolAI `/api/v1` — **не** `:8091` off-box):
register → heartbeat → `virtual-nodes/{peer}/pool/join` → `tasks/poll` → complete/requeue.
Owner-обсяг цього drain: **билд (exe/bin/apk) + runtime-worker роль**, два коміти (легі двигунів —
окремі репо), без push (B11).

## Зроблено цього сеансу (2026-10-16, rusty-engine)

- **`src/worker.rs`** (новий, PH-706) — std-only worker/APK runtime: `WorkerConfig` (LAN-first
  defaults, `GSV_LOCAL_ADDR`/UDP-route probe), мінімальний `parse_json`/`parse_task`, `execute`
  (`ping` / `rusty_chat` → `serve_url` `/v1/chat/completions`, dry-run без сокетів), білдери тіл
  (`register_body`/`heartbeat_body`/`join_body`/`complete_body`/`requeue_body`), blocking
  `http_call`/`join_once`/`heartbeat_once`/`poll_once` (header `x-gsv-edge-token`, origin
  `rusty_edge`, role `virtual_node`), `plan_lines`+`mask` — **токен ніколи не логується**. 17 unit.
- **CLI** `rusty worker [--live] [--peer-id] [--hub] [--serve] [--model] [--token-env] [--memory-mb]`
  — dry-run default друкує план (токен masked); `--live` = blocking register→join→heartbeat/poll loop.
- **`xtask build-matrix --build`** (PH-605) — гейтить `cargo build --release --target` по
  `rustup target list --installed`/host (`rustc -vV`); пропускає відсутні/невдалі cross-ланки з
  причиною (Android NDK / MSVC / cross-linker), не валить матрицю. Демо: host gnu `rusty.exe` →
  **sha256 `48b1f196…`** (617 984 B); linux/msvc/aarch64/android — skip з причиною.
- Gate: `cargo xtask check` зелений (fmt + clippy 0 + **181 тест**: 165 lib + 5 dense + 4 scaffold
  + 4 text + 3 xtask; +4 `#[ignore]` parity), dry-run `rusty worker` при порожньому env-токені показує
  `<unset>` і LAN-адресу. Один локальний коміт, **без push** (B11).

### Продовження (2026-10-16, provider live + perf)

- Провайдер `rusty-serve` піднято живим: `rusty serve -m data/models/qwen2.5-0.5b-q4_k_m.gguf`
  (`target/release/rusty.exe`, `0.0.0.0:8090`); `GET /health`/`/v1/models` OK, heartbeat тікає,
  `gsv_keep_live` → **`rusty: alive`**.
- **`50cd422`** fix(serve) **PH-504** — heartbeat-тікер кожні 15 с (idle-провайдер більше не гасне
  за 60 с; було startup+per-connection → `host_ready=false`).
- **`4359eb4`** perf(textgen) **PH-307** — `run_text`/`complete` декодують інкрементально
  (`DenseDecoder`, KV-кеш, O(n)); прибрано re-prefill усього префікса (O(n²)). Вихід незмінний.
- Заміри (0.5B Q4_K_M): `run -4` debug **91 с** → release **6.4 с**; chat 8 ток **>150 с** →
  release+incremental **~5.3 с** стабільно.
- **Наступний ботлнек → B2 `PH-203c` AVX2 / fused q4_k·q6_k matvec** (f32→quant; межа пам'яті).

### Продовження (2026-10-16, B2 QMat + PH-203c AVX2)

- **`99ec49a`** feat(forward) **B2** — `src/qmat.rs` (`QMat::{F32,Quant}` + fused `matvec`-dispatch,
  `from_model`); `BlockWeights`/`output` → `QMat`, dense-forward більше **не матеріалізує ~2 ГБ f32**
  (serve RSS ~540 МБ); golden `PH-405` відтворюється **точно**.
- **`46cebf6`** perf(kernel) **`PH-203c`** — `dot_q4_0/q4_k/q6_k_avx2` (8 lanes) + `dot_q4_k/q6_k_dispatch`
  / `matvec_*`; `QMat` типи 12/14 через них; parity avx2-vs-scalar. Заміри: serve 8-ток decode
  **~6.1 с → ~5.1 с** (~16 %); O(n²) parity-path **128.5 с → 102.5 с** (~20 %).
- **Далі:** лишається ALU-bound — AVX2/FMA для Q5_K (зараз scalar) + батч-`matvec` (кілька рядків за
  прохід вагами) **або** `PH-405b` llama-rs semantic parity **або** B6 cross-builds / B7 docker-slave.
  **7 локальних комітів** за сесію, **без push** (B11).

### Продовження 2 (2026-10-16, формати + max_tokens + Q5_0)

- **`rusty inspect`** реальної Qwen2.5-0.5B Q4_K_M: 896-ширинні тензори **не** K-quant — `output`
  **Q8_0**, `token_embd`/attn q·k·v·o/`ffn_gate`/`ffn_up` **Q5_0**, лише `ffn_down` (4864) **Q6_K**;
  домінантний скалярний шлях — **Q5_0** (~51 % MAC/токен).
- **`ca935d6`** perf(serve) **PH-501c** — `serve` хардкодив `max_new=8` (усі запити ~5 с незалежно
  від `max_tokens`); `http::max_tokens_of` (clamp 1..=512) → 1-токен **5.09 с → 0.67 с**.
- **`fc308af`** perf(kernel) — `dot_q5_0_avx2` (+dispatch, `QMat` type 6); golden точний; decode
  **~0.56 → ~0.33 с/токен**, 8-токен chat **5.06 → 3.01 с**, parity-path **128.5 → 52.6 с** (2.4×).
- **Далі:** FMA-варіанти Q5_0/Q6_K + батч-`matvec` (prefill/GEMM) **або** `PH-405b` llama-rs parity
  **або** B6 cross-builds / B7 docker-slave. **9 локальних комітів**, без push (B11).

### Продовження 3 (батч-prefill)

- Причини: `block_forward_seq` викликав `matvec` по рядку (де-квант `seq×`), а `serve` годував промпт
  по токену (`generate_incremental` → `block_forward_cached`).
- Додано `kernel::matmul_*_dispatch` + `dot_f32_dispatch` (AVX2+FMA; блок де-квантиться раз і
  переюзується по рядках), `QMat::matmul`, батчений `block_forward_seq`,
  `block_forward_prefill_cached` + `DenseDecoder::prefill`.
- Заміри: parity-path **52.2 → 19.2 с**; serve ~700-токен промпт **>180 с → ~80 с**; decode без
  регресії. Golden розширено на інкрементальний шлях.
- **Далі:** упакований int8 SIMD dot (`q8_0×q8` `vec_dot`) або register-blocked GEMM **або**
  `PH-405b` llama-rs parity **або** B6 cross-builds / B7 docker-slave. **13 комітів**, без push.

### Продовження 4 (2026-10-17, B2 SIMD bench — `PH-203`/`PH-205`)

- **`benches/quant.rs`** (новий, `PH-205`) — std-only bench (**без `criterion`**), `harness=false`,
  детермінований xorshift; для кожного quant-ядра друкує scalar-час, `*_dispatch`-час, speedup і
  `|Δ|` (sanity: SIMD == scalar-оракул). `Cargo.toml` → `[[bench]] name="quant"`.
- **Заміри (release, Qwen-форма 896²):** dot `q4_0` **2.32×**, `q8_0` **1.78×**, `q5_0` **2.12×**,
  `q4_k` **3.94×**, `q6_k` **5.31×**; matvec `q4_0` **2.30×**, `q8_0` **1.78×**; `|Δ| ≤ 4e-3`
  (SIMD==scalar до f32-округлення).
- **Фікс фікстур, не ядер:** перші прогони давали NaN/велике `|Δ|` — це були артефакти даних
  (f16-scale з random-байтів → Inf/NaN; `fill_floats` ділив на 4096, не 2²⁴; `Q6_K` має `d` у
  хвості блоку, offset **208**, не 0). Після фіксу — тихо.
- **`PH-203` x86 закрито:** SSE2 `Q4_0`/`Q8_0`; AVX2 `Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`;
  `dot/matvec/matmul_*_dispatch` (AVX2→SSE2→scalar) підключені до forward через `qmat.rs`. Лишився
  **NEON arm64**.
- Gate: `cargo test` **197 green**, clippy 0, fmt ok. **23 локальних комітів**, без push (B11).
- **Далі:** NEON (`PH-203` arm64) **або** `PH-501` (axum serve) **або** B6 cross-builds / B7 docker-slave.

### Продовження 5 (2026-10-17, PH-505 residual — RAM у `/metrics`)

- **`hub::ram_bytes()`** (новий, std-only, без крейтів): Windows — working set через
  `K32GetProcessMemoryInfo` (FFI `extern "system"`, kernel32/psapi); Linux — resident-сторінки з
  `/proc/self/statm` × 4096; інакше 0. `Metrics::to_json` тепер семплить живий RSS → `/metrics`
  віддає `ram_bytes` + `ram_mb` (окрім `tok_per_sec`/`active_experts`/`peak_experts`).
- **`ChatOutcome.active_experts`** — поле додано й протягнуто в `serve` → `metrics.record(..)`;
  на dense-шляху = 0 (наповниться з `PH-406` MoE, коли зʼявиться MoE-модель).
- Перевірка: unit `ram_bytes_reads_the_process_where_supported` + `metrics_json_shape`; live
  `:8090` → `"ram_bytes":1502031872,"ram_mb":1432.4` (модель завантажена). Окремий прогон на
  `:8095` (stub) → `ram_mb 4.6`.
- Gate: `cargo test` **198 green**, clippy 0, fmt ok. **24 локальних комітів**, без push (B11).
- **Далі:** NEON (`PH-203` arm64) **або** `PH-501` (axum serve) **або** B6/B7; `PH-505` закрито по
  суті (лишається наповнити `active_experts` з MoE-шляху `PH-406`).

### Продовження 6 (2026-10-18, PH-203d — AVX2+FMA fused dots)

- **`dot_q4_0/q5_0/q8_0_avx2`** переписано на **fused `_mm256_fmadd_ps` + два незалежні
  акумулятори** (low/high halves) замість `mul_ps`+`add_ps` в один акумулятор (розриває ланцюг
  залежності по `add`). Q8_0 додатково позбувся скалярного `[i32;8]`-гезеру → `_mm256_cvtepi8_epi32`.
- Dispatch (`dot_q4_0/q5_0/q8_0_dispatch`) і явні parity-тести гейтовано `avx2 && fma` (FMA є на
  кожному AVX2-хості з Haswell 2013). Q4_K/Q6_K лишились на `avx2` (не чіпали).
- Bench (`benches/quant.rs`, best-of-5, 8192-elem dot / 896² matvec): dot q8_0 **1.72→2.09×**
  (6740→5185 ns), q4_0 2.31→2.41×, q5_0 2.14→2.30×; matvec q8_0 **1.77→2.06×** (605k→518k ns).
  `|Δ|` без регресії (q8_0 1.34e-3→**9.8e-4** — FMA точніший за роздільні mul+add).
- Live `:8090` decode **2.27→2.68 tok/s** (Qwen2.5-0.5B Q4_K_M) — Q8_0 = LM-head, тож виграш
  одразу видно на реальному шляху.
- Gate: fmt 0, clippy `--all-targets -D warnings` 0, **198 тестів** green. **25 локальних
  комітів** (`c2102bb`), без push (B11).
- **Далі:** NEON (`PH-203` arm64, все ще без aarch64-тулчейну) **або** `PH-501` (axum serve)
  **або** `PH-502` (справжній per-token SSE) / B6/B7.

### Продовження 7 (2026-10-18, PH-203e — row-parallel matvec/matmul)

- **`QMat::matvec`/`matmul`** тепер розбивають проєкцію по рядках на воркерів
  (`std::thread::scope`), коли робота ≥ `PAR_MAC_MIN` (2¹⁸ MAC). Старі тіла збережено як
  `matvec_serial`/`matmul_serial` (fallback для типів без fused-ядра і малих проєкцій).
  Кількість воркерів — `RUSTY_THREADS` (1–256) або `available_parallelism()`.
- **`src/kernel.rs`**: `quant_row_bytes(ggml_type, n)` (страйд рядка), `quant_row_dot(t, row, x)`
  (один рядок), `matmul_dispatch(t, w, m, n, x, rows)`.
- **Головна пастка (виправлено):** перша версія ділила `matmul` по **вхідних** рядках — і кожен
  воркер де-квантизував усю матрицю (`matmul_reuse` кешує блок на всі вхідні рядки), тобто
  prefill не вигравав. Правильно ділити по **рядках ваг** (вихідних стовпцях) і збирати блоки
  назад у row-major `Out`. Після фіксу: prefill 45.6→24.7 с.
- **Біт-у-біт:** кожен рядок виконує ту саму скалярну послідовність, тож результат не залежить
  від кількості потоків — 2 нові тести `parallel_matvec_is_bit_identical_to_serial`,
  `parallel_matmul_is_bit_identical_to_serial`.
- A/B (321-tok, той самий бінарник/модель): prefill `RUSTY_THREADS=1` 45.6 с → `12` 24.7 с
  (**1.85×**); decode 2.68 → **4.2–5.1 tok/s**. Стеля = Ryzen 5 5500U (6 фіз. ядер / 12 потоків)
  під ~60% навантаженням інших GSV-сервісів.
- Gate: fmt 0, clippy `--all-targets -D warnings` 0, **200 тестів** green. **28 локальних
  комітів** (`e2646a4` + `6336afb`), без push (B11).
- **Далі (perf):** сталий thread-pool замість `thread::scope` на кожну проєкцію (~120 spawnів/токен,
  оцінно ~20% часу) — дасть ще ~1.2–1.3×.

### Продовження 8 (2026-10-18, PH-203f — persistent worker pool)

- **Спершу виміряли, чи варто:** додали в `benches/quant.rs` секцію «parallel projection vs spawn
  overhead». `thread::scope` з 12 потоками = **750–820 µs** spawn+join, тобто при ~120 проєкціях
  на токен це ~**90 ms/токен** — більше, ніж сама робота проєкції. Оцінка «~20%» була занизькою
  (~46%), тож пул робився вже не навмання.
- **`src/pool.rs`** (std-only): 12 від'єднаних воркерів, черга на `Mutex`+`Condvar`, глобальний
  `pending`-лічильник. `parallel_for(jobs, |i| …)` чекає `pending == 0`, тому позичення в замиканні
  можна безпечно стерти через `Handle` (сирий `*const ()` + мономорфізована `call`-функція) —
  `transmute` тут не компілюється (вимагає `F: 'static`). Панель-паніки ловить `catch_unwind`,
  інакше воркер і лічильник гинуть.
- **`QMat::matvec`/`matmul`** тепер віддають блоки в `Mutex<Vec<(usize, Vec<f32>)>>`, а не пишуть у
  нарізані `&mut`-слайси. **Пастка:** кількість job-ів мусить бути `m.div_ceil(chunk)`, а не
  `threads` — інакше останній воркер отримує `base > m` і панікує на `out[base..]`.
- **Не можна вкладати** `parallel_for` всередині job-а (сам себе чекатиме) — зафіксовано в doc-comment.
- Результат: gate/up 4864×896 Q5_0 **1.270→0.684 ms** (4.3–5.1× vs serial, було 2.66×);
  prefill matmul 4864×896×961 **1009→247 ms (4.08×)**; live decode **4.4→7.2–7.9 tok/s**
  (накопичувально 2.27→7.8 ≈ 3.4×). Біт-у-біт збережено (ті самі 2 тести).
- **Prefill не покращився** (321 tok ≈ 25 с і до, і після): matmul тепер 4.08×, але ~19 з 25 с — це
  послідовний attention/KV-шлях. Це наступний великий перф-зріз, не кернели.
- **Обережно з вимірами:** на цьому боксі цифри decode стрибають 2–8 tok/s залежно від того, що
  ще працює (свіжий процес дає стабільні 7.2–7.9; після важкого prefill/бенчу — 2–4). Міряти
  лише на щойно перезапущеному `:8090` і кількома послідовними викликами.
- Gate: fmt 0, clippy `--all-targets -D warnings` 0, **203 тести** green. **30 локальних комітів**
  (`72b570a`), без push (B11).
- **Далі:** паралельний/векторизований attention prefill (найбільший залишок), далі NEON (`PH-203`
  arm64 — без тулчейну) / `PH-501` (axum) / `PH-502` (per-token SSE).

## AUTO-DIRECTIVE (owner, 2026-10-15; оновлено 2026-10-17) — на наступне `agi`

Наступного `agi`: **НЕ питати вибору бенду** — одразу брати з черги.

- **`PH-405b` — ✅ ЗРОБЛЕНО (2026-10-17).** llama-rs semantic greedy-parity: знайдено
  й виправлено **биті q/k/v-біаси Qwen2** (`BlockWeights.{q,k,v}_bias`) + **RoPE
  GPT-J→NeoX**; наш greedy тепер байт-у-байт із записаним оракулом (55/12/48). Гейти —
  `tests/moe_parity.rs` (Гейт A tokenizer byte-exact PASS; Гейт B офлайн+live-оракул),
  факти — `docs/research/llama-rs-parity.md`. Golden перезахоплено. Деталі — «Продовження 6»
  у `docs/HANDOFF_NEW_SESSION.md`.
- **`PH-507` — ✅ E2E ЗРОБЛЕНО (2026-10-17).** Провайдер `rusty-serve` у hub-каталозі працює
  через живий хаб `:9999` → `rusty serve :8090`: JSON-відповідь і SSE-пасстру (`.x-gsv-mcp: sse`).
  Корінь давнього `null` — **незакритий корінь** у JSON `textgen::chat_response` (фікс
  `chat_completion_body` + тест `worker::parse_json`); плюс читання тіла за `Content-Length`
  (`serve.rs`/`http.rs`). Деталі — «Продовження 7» у `docs/HANDOFF_NEW_SESSION.md`. **Лишається
  в межах PH-507:** WiFi multi-host (band 233) і provider `rusty/*` у OpenCode/Cursor.
- **Next:** або довиконати решту `PH-507` (multi-host + IDE-chat), або **NEON (`PH-203` arm64)**,
  `PH-501` (axum serve), B6 cross-builds / B7 docker-slave. **B2 x86 SIMD + bench (`PH-203`/`PH-205`)
  — ✅ зроблено** (див. «Продовження 4»).

## Session wire (виправлено 2026-10-15, owner-згода на push налаштувань)

- **Проєктна папка — тільки `S:/rust/rusty-engine`.** Причина вчорашнього збою: OpenCode
  Desktop зберіг проєкт `rusty-engine(moe)` під неіснуючим шляхом
  `S:/rust/CoreBoard_Labs_shop/rusty-engine(moe)` (у лозі — `ENOENT` + сесійні `Aborted`),
  тому повідомлення «з’їдалися», а модель-сервер виглядав мертвим. Видаліть той запис із
  recents Desktop-а; відкривайте або `S:/rust/rusty-engine`, або `S:/rust/GSV/gsv.code-workspace`
  (GSV-first) — папка rusty-engine там уже є.
- **`opencode.json`** (корінь проєкту) вмикає в будь-якому вікні: skills = GSV-кит
  (`S:/rust/GSV/.agents/skills`, не копіюємо сюди за `GSV_AGI_PATH`), MCP `gsv_mcp_openbot` =
  stdio `S:/rust/GSV/target/live/gsv-mcp.exe --repo-root S:/rust/GSV` (тікети/keep-live/board),
  instructions = GSV `AGENTS.md` + локальний `AGENTS.md` + цей NEXT. Тобто `agi` у цьому
  вікні = той самий дрain-контур, що у GSV/poolAI.
- **Модель-сервери / routing (перевірено 2026-10-15: HTTP 200 + SSE, hub-route Ok):**
  чат-тести йдуть **через hub omni** `http://127.0.0.1:9999/api/omni/v1` — provider `gsv`
  у глобальному `~/.config/opencode/opencode.jsonc` з **обома локальними тієрами**
  (`lama-2.8` deep, `lama-1.5` fast). Hub сам перемикає ланку: живі локальні моделі →
  локальний лейн, хмара-фолбек з cooldown-скіпом мертвих хостів (offline-first, `data/omni_quota.json`).
  Прямі fallback-провайдери без хаба: `llama-deep` = `:8080/v1` (довгенні генерації — напряму
  швидше), `llama-fast` = `:8082/v1`. **Дев-сесії `agi` — на `opencode-go`** (дефолт; хмара,
  завжди жива; `small_model` теж `qwen3.8-flash`, бо muse-spark рядки блокує Privacy-політика
  Go — звідси й «ламалося» вчора на тайтлах). Ручне перемикання в OpenCode — вибір моделі;
  у Cursor — Settings → Models → **Override OpenAI Base URL** → `http://127.0.0.1:9999/api/omni/v1`
  + custom-моделі з `GET /v1/models` (canon `GSV_OMNI_CATALOG.md`). OmniRoute `:20128` —
  **policy-down**, не піднімати з `agi`.
- **Owner-директива (2026-10-15) — `PH-507` після `PH-405b`:** зареєструвати `rusty serve`
  як **локальний provider-row у GSV hub-каталозі за зразком `bunke-rock`** (`catalog::host_ready`
  гейт на heartbeat `target/live/rusty_heartbeat.json` + модельний файл, kind `local`, fail-open):
  OpenAI-compat поверх B5-serve, WiFi **multi-host** (LAN-first band 233, `0.0.0.0`-bind через
  hub), авто-перемикання local↔cloud у `GET /api/omni/route`, SSE-стрімінг. Тест-чат чіпає
  `rusty/*` так само, як нині `gsv/lama-*`. Код хаба — окремий зріз у `S:/rust/GSV`
  (`src/boxes/omni/catalog.rs`), код двигуна — у `S:/rust/rusty-engine`.
- **Push-згода owner (2026-10-15, оновлено 2026-10-29):** GitHub-remote `platinoff/rusty-engine` —
  **public** (MIT). Ключі хаба лишаються в середовищі, не в дереві. 2026-10-21 власник зняв
  B11-обмеження на push. CHANGELOG і `THIRD-PARTY-NOTICES` лишаються за B11 (`PH-1105`).

## Стан

**B0 = `[x]`** (2026-10-14) — portable-plugin `S:/rust/rusty-engine`: pure-Rust MoE-двигун
(GGUF-first), MIT, під GSV-хабом; workspace + bin `rusty` + `xtask`; Rust-MoE `top_k`-роутер.
**B1 = `[x]`** (2026-10-14) — GGUF-чанкер завершено: header+KV→tensor-info→mmap/staged→
block-sizes+Q4_0/Q8_0 dequant→tokenizer-meta. clippy `-D` 0. Коміти локальні,
**без push** (GitHub remote — B11 `PH-1105`).

## Наступний крок

Done цього сеансу: **B1** (контейнер + real-file parity + **byte-level BPE encode/decode**),
баг `ggml_dtype` знайдено/виправлено; **B4-core** (`PH-401/402/403/406a` router/SwiGLU/shared
+ `moe_layer_forward`); **B3-primitives** `PH-301..304` + `PH-305a/c/d/e` (RMSNorm/attention/
paged-KV/sampler + real mmap→Q6_K dequant + `ModelConfig` + `block_forward` + `validate`).
**B3 `PH-305`/`PH-306` ЗАВЕРШЕНО** — `src/runner.rs` `DenseRunner` = повний multi-layer forward
на справжній Qwen2.5: `block_forward_seq` (causal-GQA + RoPE, per-row SwiGLU + residual) →
final rmsnorm → `output` → logits. `quant::dequant` додав **F32/F16** гілки (норми реальних
моделей). `tests/dense_gen.rs`: synth 2-layer greedy→token 4 + `#[ignore]` real-Qwen prefill
→ **151 936 finite logits** (усі 24 шари, pure-Rust). CLI `rusty run -m <model> -t "ids"
[--max-tokens N]` (PH-306, numeric tokens). **+ B2 `PH-204` fused K-quant dot/gemv** —
`dot_q{4,5,6}_k`+`matvec_q{4,5,6}_k` per-block stack `[f32;256]`, relative-parity vs
`dot(dequant_qX_k, b)`. **+ B4 `PH-404` expert-cache LRU** (`src/cache.rs` — budgeted
LRU + pin + prefetch, longest-first → atomic ids); **`src/gpt2.rs`** std-only GPT-2/Qwen2 pre-tokenizer
(`gpt2_pre_split`, wired into `Bpe::encode`). **+ B2 `PH-202` repack** (`src/repack.rs`,
`RepackedQ4_0`/`Q8_0` — contiguous scales + de-interleaved nibbles, **exact** vs the
fused kernels). **+ B3 `PH-306b` text pipeline** (`src/textgen.rs` `TextRunner`
= Bpe + DenseRunner; `rusty run -p "text"` prints generated text; `tests/text_gen.rs`
synth round-trip). **+ B3 `PH-307` incremental decode + KV** (`forward::LayerKv`+
`block_forward_cached`, `runner::DenseDecoder` — O(1)/крок, `full == incremental`
еквівалентність). **+ B3 `PH-304b` sampler wiring** (`GenerationOptions.repetition_penalty`,
`infer::SeedRng` xorshift64*, `DenseRunner::generate_with` — temp/top-k/top-p/repetition,
`temp<=0`==greedy). **+ B4 `PH-404b` MoE forward через cache** (`moe_layer_forward_cached`
→ `get_or_load` per expert; == resident forward при детерм. loader). **+ B2 `PH-201d` fused Q5_0 dot/gemv** (closes quant matrix). **+ B4 `PH-401b` exact `noaux_tc` routing** (`route_noaux_tc` — group score = sum of top-2, distinguishes from `route_group`). **+ B4 `PH-403b` MoE block forward** (`attention_forward_cached` core + `moe_block_forward`; 1-expert==dense 1e-5). **+ B5 `PH-501a` std-only HTTP serve** (`src/http.rs` pure `route()` + `src/serve.rs` TcpListener pump + `rusty serve`; loopback wire-тест). **+ B5 `PH-502` SSE-стрімінг** (`sse_body` chunk-події + `[DONE]`, `route` → `text/event-stream`). **+ B5 `PH-504` keep-live heartbeat** (`hub::Heartbeat`/`is_fresh`/`write_heartbeat`; serve stamp при startup+кожне conn; CLI `rusty heartbeat`). **+ B5 `PH-505` metrics** (`hub::Metrics` record/tok_per_sec + `GET /metrics`). **+ B5 `PH-501b` serve_with_model** (real TextRunner → `POST /v1/chat/completions` BPE→generate→decode; `extract_message_content` std JSON reader; CLI `rusty serve -m`). **146 тести** (134 lib + 5 dense + 3 text + 4
scaffold), clippy `-D` 0, ratio Rust ~96%. Модель у `data/models/` (gitignored).
**Checkpoint:** зріз стану — `docs/STATUS.md`; порівняння рушіїв —
`docs/research/engine-landscape-2026.md`; offset-семантика — `docs/research/`.

## Порядок `agi` за логікою побудови (strict queue)

Порядок смуг (roadmap): `фундамент → GGUF → quant → dense → MoE → **serve → build-matrix →
docker → supervisor → dist-MoE → UI → distribs/publish**`. B1–B4 закриті (крім parity/run на
зовнішніх даних). Черга `agi` по максимуму, кожен зріз = тікет + один локальний коміт:

1. **B5 serve** — `PH-504` keep-live heartbeat `target/live/rusty_heartbeat.json` (15s tick,
   `hub.rs`) · `PH-505` метрики tok/s·RAM·active-experts endpoint · `PH-503` prompt-slot.
2. **B6 build-matrix** — `PH-601` `rusty.exe` gnu+msvc · `PH-602` Linux x86_64 · `PH-603`
   aarch64 · `PH-604` Android arm64 (cargo-ndk/Termux, **no Docker**) · `PH-605`
   `cargo xtask build-matrix` + SHA-256 · `PH-606` feature-gated backends.
3. **B7 docker** — `PH-701` bollard client · `PH-702` образ · `PH-703` LAN/Wi-Fi expose
   (band-233 LAN-first) · `PH-704` dry-run/`--live` gate · `PH-705` lifecycle contract.
4. **B8 supervisor (Rust k8s-lite)** — `PH-801..807` registry/heartbeat/lease/placement/
   watchdog + MCP `gsv://` fleet.
5. **B9 dist-MoE** — `PH-901..906` expert-parallel sharding + cross-node KV.
6. **B10 UI** — `PH-1001..1006` Rust-рендер `src/ui.rs` + ui-glue LOC-ratchet.
7. **B11 distribs/publish** — `PH-1101..1106` semver/CHANGELOG · `xtask dist` · MIT
   attribution · **GitHub push (owner згода — єдиний дозволений push)**.

**Зовнішні гейти (чекають owner/підлогу, NOT pure-`agi` std-slice):** ~~`PH-405` llama-rs
greedy-parity~~ ✅ **`PH-405b` done 2026-10-17** · `PH-406` real MoE `.gguf` у `data/models/` ·
`PH-203` SIMD (`core::arch`, arch-gated). Ці робляться окремими зрізами коли підлога готова.

## llama-rs parity (`PH-405b`) — ✅ ЗРОБЛЕНО (2026-10-17)

Гейт уже живе в `tests/moe_parity.rs`; запуск (оракул — на тій самій 0.5B, `:8085`):

```bash
# оракул (S:/rust/llama-rs) — НЕ чіпати живої llama-fast :8082 (1.5B)
./target/release/llama_serve.exe models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --port 8085 --model-name qwen05-oracle --max-tokens 12 --temperature 0.0
# Гейт A (tokenizer byte-exact) + Гейт B офлайн (записаний оракул, без мережі)
cargo test --release --test moe_parity -- --ignored
# Гейт B live (потребує PH405B_ORACLE_URL)
PH405B_ORACLE_URL=http://127.0.0.1:8085/v1/chat/completions \
  cargo test --release --test moe_parity -- --ignored greedy_parity
```

Знайдені й виправлені помилки: **q/k/v-біаси Qwen2** (головна) + **RoPE NeoX**. Результат —
байт-у-байт збіг (55/12/48). Деталі — `docs/research/llama-rs-parity.md`, «Продовження 6»
у HANDOFF.

## Контекст-дисципліна (кожен бенд «мільйон»)

Один agi-зріз = обмежений тікетами → std-only попереду → deps-зріз окремо → HANDOFF/NEXT
несуть стан → **один локальний коміт**. Фактаж кешуємо в `docs/research/`, ресерч — у
subagent-ах. Не тягну весь llama.cpp/vLLM у вікно за раз.

## Тікети на дошці

- `rusty-engine-bootstrap` (B0) — 10/10 **done** (сесія 2026-10-14).
- `rusty-engine-gguf` (B1) — банда **завершена**: `PH-101..107` + **`PH-105b`** (BPE) **done** (2026-10-14).
- `rusty-engine-moe-core` (B4) — `PH-401/402/403` + `PH-406a` + **`PH-404` expert-cache LRU** + **`PH-404b` MoE forward через cache** **done**; `PH-405/406/407` **open** (реальна MoE GGUF + llama-rs-оракул).
- B3 primitives + **`PH-305a/c/d/e`** + **`PH-305`/`PH-306`** **done** (real Qwen2.5 24-layer
  dense forward OK, CLI `rusty run`). `PH-305b` (HF BPE) + `PH-405` (llama-parity) **open**.
- B2 — `PH-201` + `PH-201+` + **`PH-201c` (Q5_0)** + **F32/F16 dequant** **done**; `PH-202..204` **open**.

## Reminder (session law)

Global-first (`S:/rust/GSV/AGENTS.md`); MSYS2 bash; ratio 95–100%; Rust-MoE-ядро (не лінкуємо
C++); Docker-only-Win/Linux + Android-no-Docker; GSV hub = master supervisor; dry-run default;
push тільки B11.

### Продовження 9 (2026-10-18, PH-203g — RoPE раз на позицію + повернутий KV)

- **Знайшли справжнє вузьке місце prefill:** `block_forward_prefill_cached` кликав `rope()`
  на кожну пару (query, key) — ~723k разів на 321 токен, — а `rope()` сам рахує `powf` **на
  кожен елемент** і алокує `Vec`. Це і були ті ~19 з 25 секунд, а не attention-математика.
- **`infer::rope_freqs(d, base)`** — таблиця `base^(-2i/d)` один раз на модель;
  `rope_in_place` крутить голову з нею; `rope()` лишився обгорткою (той самий f32-результат).
- **KV-кеш тепер зберігає вже повернуті ключі** (був контракт «raw, rotate on read»). Це
  прибирає з decode повторне обертання кожного кешованого ключа на кожну голову на кожен
  токен. Оновлено обидва письменники (`attention_forward_cached`,
  `block_forward_prefill_cached`) і єдиного читача; еквівалентність тримає
  `block_forward_cached_matches_seq_over_prefix`.
- **Prefill attention:** Q/K-рядки повертаються цілком раз на позицію (а не раз на голову на
  query), один scratch для scores/probs замість `Vec` на кожен query. V-накопичення
  переставлено на `for j { for d }` — порядок сум на елемент той самий (j зростає), але
  внутрішній цикл суміжний → векторизується.
- **Gates:** оракул llama-rs (55/12/48) і `PH-405` greedy fingerprint (re-prefill **і**
  incremental) проходять без змін. Fingerprint зловив реальний баг у середині зрізу —
  загублений `add_bias_rows(v_all, v_bias)` у `block_forward_seq` (не в тому файлі, який я
  правив останнім, тому «на око» не видно).
- **Замір (свіжий процес, 12 потоків):** prefill 321 tok **25.5 → 5.89 s** (4.3×),
  961 tok **190.9 → 29.1 s** (6.6×); decode **7.4 → 10.35 tok/s**. Накопичувально з початку
  сесії: decode 2.27 → 10.35 (**4.6×**), prefill 45.6 → 5.9 s (**7.7×** на 321 токені).
- Gate: fmt 0, clippy `--all-targets -D warnings` 0, **203 тести** green (+ `--ignored`:
  dense_gen, 3× moe_parity, numeric_parity). **32 локальні коміти** (`5f1641b`), без push.
- **Далі:** (а) паралелити attention по головах через `pool::parallel_for` (14 голів,
  залишок prefill), (б) q8_0-ядро: seril matvec 896² = 0.55 ms ≈ 1.5 GMAC/s — значно нижче
  очікуваного для AVX2, схоже на вузьке місце в конвертації i8→f32.

### Продовження 10 (2026-10-18, PH-203h — head-parallel prefill attention)

- Після `PH-203g` у prefill лишився **послідовний цикл по головах**. Голови незалежні й
  пишуть у власні `head_dim`-блоки, тому їх можна роздати наявному пулу без зміни результату.
- **`src/forward.rs`**: `attention_head_ctx(...)` — один per-head кернел; його ж
  використовують обидва prefill-шляхи (`block_forward_seq` з prompt-local K/V і
  `block_forward_prefill_cached` з KV-кешем), бо layout однаковий (`pos_end × kv_dim`).
  `attention_prefill(...)` збирає голови в `seq × q_dim`; паралельно — від
  `PAR_SEQ_MIN = 32` токенів (нижче hand-off у пул дорожчий за роботу).
- Два дубльовані inline-цикли attention видалено; числовий порядок сум на елемент не змінено.
- **Замір:** prefill 961 tok 29.1 → **23.5 s** (1.24×; від початку сесії 190.9 s = **8.1×**),
  321 tok 5.89 → 5.56 s; decode без змін (10.4–10.9 tok/s).
- Gate: fmt 0, clippy `-D warnings` 0, **203 тести** green + усі `--ignored` (dense_gen,
  3× moe_parity, numeric_parity). **34 локальні коміти** (`fecffa1`), без push.
- **Далі:** залишок prefill — сам matmul (17 GMAC/s). Великий резерв: q8_0-ядро
  (serial matvec 896² ≈ 0.55 ms ≈ 1.5 GMAC/s — підозріло мало для AVX2; ймовірно конвертація
  i8→f32 і відсутність int8-множення). Це вже зміна числової схеми, тому окремий зріз з
  оракулом.

### Продовження 11 (2026-10-21 — синк боксів/доків + push, старт наступної сесії)

- Owner-директива 2026-10-21: синхронізувати бокси/доки зі станом репо **і зробити push**
  (B11 «без push» знято власником; GSV-канон: `git push` + самарі — останній крок сесії).
- Стан гілки: **35 локальних комітів** (`ef0378a`, PH-203f/g/h + доки) → `origin/main` (**запушено 2026-10-21**).
- Дошки GSV (2026-10-21): створено два open-тікети на наступну сесію —
  `t-1792585619484828300` (екосистема: `rusty-serve` у `routing.fallback_order` + `host_ready` + keep-live)
  і `t-1792585623805073700` (двигуни: q8_0 integer-dot kernel з oracle + golden).
- **Наступне (окремий зріз):** q8_0-ядро з int8-множенням (зараз serial matvec 896² ≈ 0.55 ms ≈ 1.5 GMAC/s,
  конверсія i8→f32 на блок); або matmul throughput (~17 GMAC/s). Зміна числової схеми →
  оракул + `RUSTY_CAPTURE_GOLDEN=1`, і **завжди** `cargo test --release -- --ignored` після правок
  `src/forward.rs`. Decode міряти лише після свіжого рестарту `:8090`.

### Продовження 12 (2026-10-21, PH-203i — f16-widening + q8_0 integer-dot)

- Міф про «i8→f32 конвертацію» розвіяно: вузьким місцем був `quant::f16_to_f32` з `f64`+`powi`
  **на блок**. Точне бітове розширення (subnormal/Inf/NaN збережено, enumeration-тест на всі
  `u16`) дало dot_q8_0 **9.55×** (5.34 → 0.64 µs), matvec 896² **11.8 GMAC/s** (було 1.5),
  QMat-prefill matmul 5.44×; числа forward **не змінились** (`--ignored` 5/5 без recapture).
- Live `:8090` після свіжого рестарту: decode **27.6 tok/s** (було 10.9), prefill 961 tok
  **23.46 s** (без змін — q8_0 лише фінальна проєкція).
- Для тікета додано `Q8Activation` + `dot_q8_0_i8` (scalar/SSE2/AVX2, біт-у-біт) і
  `matvec_q8_0_i8`/`matmul_q8_0_i8`; після f16-фіксу int8 **повільніший** за float (0.89×), тому
  в `QMat` не підключений. Див. `benches/quant.rs`, HANDOFF §Продовження 16.
- **Далі:** залишок prefill — q5_0/q4_k matmul (QMat 5.4× над serial) і, за потреби,
  head-parallel matmul; decode-стеля тепер інша — профілювати наступний домінантний блок.
- Gate: fmt 0, clippy `-D warnings` 0, **193 lib + 19 інтеграційних** + 5 `--ignored`.

### Продовження 13 (2026-10-21, row-batched prefill matmul — виміряно, відкочено)

- Гіпотеза: `matmul_reuse` латентнісно впирається в один 4-FMA-ланцюг + hsum на кожен (блок, рядок);
  батч 4 вхідних рядків на один де-квантований блок мав дати ILP без зміни порядку сум (біт-у-біт).
- Результат: `matmul_reuse_avx2` + scalar-оракул (`matmul_row_batched_is_bit_identical_to_scalar`,
  біт-у-біт зелено), але **повільніше**: 4864×896×961 — старий 321 ms, refactor 213 ms, батч
  **573–648 ms** на тому ж бінарнику. **Відкочено**; дерево чисте. Узгоджується з §Продовження 4
  (f32-matmul нечутливий до форми циклу).
- Урок про заміри: незмінений код давав 156 ms у сесії PH-203i і 321 ms сьогодні (фон ~2×) —
  A/B тільки в межах одного прогону.
- **Далі:** перед новими правками prefill виміряти частку attention у 23.5 s; для matmul —
  repack layout (PH-202) або K-quant dequant-once на 256, не перестановка циклів.

### Продовження 14 (2026-10-22, PH-203k — activation tiling + row-split проєкцій)

- Знайдено справжній ботлнек prefill-matmul: це **трафік `X`**, не форма циклу. Старий
  `matmul_reuse` сканував усі 3.3 MiB активацій на кожен ваговий рядок (≈16 GiB з L3 на проєкцію),
  а `QMat::matmul` ділив роботу по стовпцях, тобто 12 воркерів годували той самий потік.
- Зроблено: `MATMUL_ROW_TILE = 16` (57 KiB, L2) в `kernel::matmul_reuse` — біт-у-біт, тест
  `matmul_activation_tiling_is_bit_identical`; `QMat::matmul` ділиться по **вхідних рядках**
  (кожен воркер ~290 KiB `X`, ваги ≈36 MiB на всіх), старий варіант — `matmul_split_cols` для A/B.
- Заміри (один процес): serial 4864×896×961 1469→**897–1103 ms**; decomposition A/B
  cols→rows **248→190 ms (1.30×)**, повтор 344→291 (1.18×). Live prefill 961 tok 26.9–27.3 s на
  завантаженому боксі — end-to-end не заявляємо (rebook + llamas + gsv у фоні).
- **Порт:** rebook зайняв `127.0.0.1:8090` (rusty слухає `0.0.0.0:8090`) — проби гнати на LAN:
  `bash target/live/prefill_probe_lan.sh`, не через `127.0.0.1`.
- **Далі:** латентність `dot(32)`+hsum на блок — повний f32-акумулятор по рядку (один hsum)
  змінює порядок сум, тому це окремий числовий зріз з `RUSTY_CAPTURE_GOLDEN=1`; інакше
  dequant-once 256 / repack PH-202 / замір частки attention.

### Продовження 15 (2026-10-22, PH-203l — full-row f32 акумулятор, числовий зріз)

- `kernel::matmul_reuse` більше не кличе `dot` на кожен 32/256-блок: ваговий рядок
  дейквантизується **цілком** (`dequant_row`) у буфер `n` f32 і дотримується проти рядка `X`
  одним викликом `dot_f32_dispatch` → **один hsum на `(row, r)`** замість 28 (для K-квантів — 3–19).
- Порядок сум інший (8-смуговий акumulator по всьому рядку vs hsum-на-блок + f32-додавання),
  тому це числовий зріз. Старий шлях лишено як `matmul_reuse_blocks` +
  `matmul_q5_0_blockwise` (`#[doc(hidden)]`): оракул і бенч-A/B. Новий тест
  `matmul_row_wise_accumulator_matches_block_wise` тримає розбіжність ≤1e-4 відносної на
  896-широкому рядку (факт: ~2e-5).
- **Golden не перезахоплювався:** `cargo test --release -- --ignored` з новим акумулятором
  пройшов без recapture — greedy-fingerprint (re-prefill + incremental/serve) **не зрушив**.
  Це головний доказ, що зміна — лише f32-округлення, а не семантика.
- Заміри (`cargo bench --bench quant`, один процес, min-of-7 interleaved):
  single-thread Q5_0 4864×896×961 **block 805.9 → row 606.3 ms (1.33×)**; serial 1469 (PH-203j)
  → 859 ms; QMat parallel 92.5 ms = **45 GMAC/s** (9.29× над serial). Tile sweep став плоским
  (961→606.7, 16→610.8) — тайлінг більше нічого не дає, кандидат на спрощення.
- Гейт: fmt ok, **195 lib** + integration green, clippy 0, 5 ignored parity green.
- **Live:** release + `spawn_threads.ps1 -Threads 12`, проба на LAN — prefill 961 tok
  **18.93 / 19.04 s** (було 26.9–27.3 s у §14) — перший end-to-end виграш після PH-203h.
- **Далі:** tile-цикл тепер зайвий (спростити або прибрати `MATMUL_ROW_TILE`); далі — заміряти
  частку attention у prefill, dequant-once 256 для K-квантів, repack layout (PH-202), 4-рядковий
  блок (`dot` по 4 рядках `X` за один прохід ваги — більше FMA без нових hsum).

### Продовження 16 (2026-10-22, PH-203m — профайлер: matmul 84.4 %, attention 9.4 %)

- `src/profile.rs` + `RUSTY_PROFILE=1`: стадії `matvec`/`matmul`/`attention` атомарними
  лічильниками, звіт у `DenseDecoder::prefill` (serve) і один раз у `prefill_logits`; плюс
  розбивка `matmul` за формою. Вимкнено — один relaxed load на проєкцію.
- Live 961 tok: wall 20.2 s = matmul **84.4 %**, attention 9.4 % (1.9 s), other ~6 %. Attention
  не ботлнек (у 9× дешевший за matmul).
- **Down-проєкція `896×4864` = 10.0 GMAC/s** проти 34.8–36.0 у `4864×896`/`896×896`/`128×896`:
  24 down-виклики = ~60 % усього matmul-часу. Причина — `n=4864` → rowbuf 19.5 KiB + тайл
  `X` 312 KiB не влазять в L1, `dot` тягне з L2.
- Стеля: 1 FMA на 2 завантаження = ліміт load-портів AVX2 (6.9 GMAC/s ≈ 82 % від 8 MAC/цикл).
  Важіль — **register blocking на 4 рядки `X`** (4 FMA / 5 loads ≈ 1.9×, біт-у-біт); альтернатива
  для широких форм — K-chunking 1024 (числовий зріз).
- Логи профілю: `target/live/rusty_prof.{out,err}.log`; `target/live/profile.txt` вмикає профіль
  у `launch_serve.vbs` (видалити файл = вимкнути).

### Продовження 17 (2026-10-22, PH-203n — prefill 15.2 → 10.4 s, усе біт-у-біт)

- **4-рядковий мікрокернел** `dot_f32_avx2_x4` (`dot_f32_x4_dispatch`, `MATMUL_ROW_GROUP = 4`):
  1 FMA / 2 loads → 4 FMA / 5 loads. Хвіст падає на одиночний `dot_f32_dispatch`.
- **Двовимірне блокування** `matmul_reuse`: `MATMUL_ROW_TILE = 96` тепер **зовні** циклу ваг,
  `MATMUL_R_BLOCK = 1024`. Тайл = амортизація дейкванту (`MAC/tile`), не L2-трюк; старий
  порядок перечитував `X` з DRAM на кожен ваговий рядок (16.8 GiB на down-проєкцію).
- **Вісь паралелізму за розміром `X`** (`QMat::matmul`, `MATMUL_X_L3_BUDGET = 6 MiB`): рядки,
  поки `X` влазить у L3; інакше вихідні рядки (`matmul_out_rows`).
- Один потік: gate/up 606 → **199 ms** (21.0 GMAC/s), down 688–914 → **218 ms** (18.9).
  Пул: gate/up рядки **74.5 GMAC/s**, down вихідні рядки **57.7** (рядковий поділ там 16.3).
- **Лайв 961 tok: 10.44 s** (matmul 69.2 %, attention 19.3 %, форми 36–60 GMAC/s).
- Гейт: 199 lib + integration, clippy 0, `--ignored` (fingerprint + moe_parity + real qwen) ok,
  golden не перезахоплювався.
- **Далі:** attention (2.0 s, 19.3 %) — вже head-parallel, дивитись `attention_prefill_inner`;
  `other` ~11 %; NEON; `rb` для `m > 1024`.

### Продовження 18 (2026-10-22, PH-203o — prefill attention 2.0 → 0.84 s)

- Attention був **скалярним**: оцінки `zip().map().sum()` (1 MAC/цикл) і зважена сума значень
  елемент-за-елементом. Тепер оцінки — `dot_f32_x4_dispatch` (одне завантаження `q` на 4 ключі;
  числовий зріз, fingerprint збігся), значення — `axpy_f32_dispatch` (AVX2 `mul`+`add`,
  **біт-у-біт**, тест на довжинах 1/7/8/9/64/67).
- Розподіл: 14 голів × 4 round-robin «раунди» = 56 завдань замість 14 (було дві хвилі на 12
  потоках); рядки чергуються, бо рядок `i` коштує O(i). Тест
  `prefill_attention_row_rounds_are_bit_identical`.
- Лайв: attention **812–880 ms** (було 2018), prefill **9.12–9.90 s** (було 10.44); matmul 77 %,
  `other` ≈ 11 %.
- Гейт: 201 lib + integration, clippy 0, `--ignored` зелений, golden не перезахоплювався.
- **Далі:** `other` ≈ 1 s (rmsnorm/RoPE/KV-copy/swiglu) — додати стадію в профайлер; потім NEON.


