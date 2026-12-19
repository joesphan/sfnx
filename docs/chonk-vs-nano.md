# Standalone `chonk` port vs upstream `FNX_MODEL=nano` (PR #48)

Archived in fork branch `chonk` (tag `chonk-archive-2026-12-19`). Upstream `main` now carries
Mistral 5 Nano on the shared sFNX engine (`FNX_MODEL=nano`, `serve/sfnx-nano.json`); the upstream
maintainer closed PR #43 because the standalone `chonk` engine was a second engine surface to
maintain alongside the shared one.

## What each side built

| | Our fork branch `chonk` (PR #43) | Upstream `main` (PR #48, 2026-12-19) |
| --- | --- | --- |
| Code | 78 `src/chonk*` files, ~37.5k lines; own loader, forward, rows, ring, serve protocol | ~3.2k lines of `src/nano_*` model code on the shared engine (lanes, windows, CUDA graphs, batcher, conversation cache, front end, vision) |
| Model / quant | Native MXFP4 trunk (53.4 GB); Q4_K_M refused (needs Q6_K expert-down kernel) | Unsloth UD-Q4_K_XL (dense Q8_0 + MXFP4 experts) + Q8_0 MTP draft (`mtp-…-Q8_0.gguf`) |
| Cards | 2-card fused N-stride ring is the fast path; 3+ card exchange falls back to pinned-host D2H/add/H2D | 2/3 cards measured; 4/6/8 build; n-card ring; experts-in-RAM fallback (`FNX_EXPERT_RAM_GIB`) |
| Concurrency | `chonk_serve` two slots, FIFO over one sequence; one forward at a time | Shared batcher: 6 lanes, batched windows, CUDA graphs, conversation cache, prefix pages |
| Speculation | MTP built then rejected (60.5% top-1; verify window 18–30 ms; 0.95 ms head pass/draft); lookup 17–24%, off in shipped config (`--lookup-k 0`) | Draft block from Q8_0 MTP + n-gram lookup, `--spec 3`, `--lookup 15`; window graphs and batched lanes; draft experts Q4_0/Q2_0 |
| Vision | mmproj probed; not wired into serve | Pixtral mmproj through `bin/sfnx-vision`; front marker layout |
| Front end | Custom chonk protocol + tokenizer pack; basic OpenAI path | Shared front: chat template, tool calls, thinking budget, sampling defaults, reasoning retries |
| Exactness gate | Strict bit-identical f32 ring recipe `1024/1024 ... 0.000e+00`, token identity vs llama.cpp | KL/top-1 within llama.cpp CPU-vs-CUDA gap; fp16 ring sums default (`FNX_RING_F32=1` gives fp32 at ~30% decode cost) |

## Performance (2× V100-32GB PCIe)

| Metric | Ours (chonk, 2 cards) | Upstream nano (2 cards) |
| --- | --- | --- |
| Single token / window, no drafts | **7.58–7.59 ms (131.8–131.9 tok/s)** | 7.85 ms (127 tok/s) |
| Prompt reading | 2497 (chunk 1024) / 2825 (chunk 4096) tok/s; B24 ring 2547 / 3001 | 3234 / 3230 tok/s (8k / 32k) |
| Code edit, served greedy | 131.9 tok/s ceiling (no working drafts) | **490–503 tok/s** |
| Prose, served sampling | ceiling 131.9 tok/s | **~150 tok/s** |
| 3 cards | not tuned (host fallback exchange) | 502–517 code edit; 6 lanes 456 combined; 114k prompt 3432 tok/s |

Our kernel-level single-token decode is slightly faster, and our strict bit-identical f32 ring
kept exactness tighter. Upstream wins the served workloads by 3–4× because it reuses the engine's
draft/window/batch machinery and ships Q8_0 MTP + lookup drafts that actually pay off in its
cheaper batched windows. Three-card and multi-lane workloads have no equivalent in ours.

## Why ours failed

1. **Wrong integration shape.** It was a parallel engine (~37.5k lines) duplicating loader,
   forward, ring, serve and tooling instead of adding a model layer to the shared Engine. The
   maintainer explicitly rejected maintaining two engines once PR #48 integrated Nano into the
   existing one.
2. **Speculation was unusable in our architecture.** Our `Forward::verify` rode the prefill rows
   path (18–30 ms per 2–16-row window) and the MTP draft ran the full 262k-vocab head (~0.95 ms of
   a 1.31 ms draft step). Without lanes/graph-captured windows/batch planning, neither MTP
   (60.5% top-1, 2.08 tokens/round) nor lookup (17–24%) could beat 7.58 ms/token.
   Upstream reuses window graphs, sparse draft vocab/experts and batched lanes; the Q8 MTP file
   landed as their shipped draft.
3. **No batching / graphs / cache / vision / front reuse.** Our serve serialized slots FIFO; the
   shared engine already had 6-lane batching, graph replay, conversation cache, experts-in-RAM,
   vision and a full OpenAI/Anthropic front end. Rebuilding those was never on our path.
4. **2-card-only fast path.** The fused ring exchange was written for `nc == 2`; 3+ cards fell
   back to a host sum, while the maintainer's production box is 3 cards and upstream's n-card
   ring covers 2 and 3 (and builds 4/6/8).
5. **Exactness vs speed trade.** We made bit-identical f32 sums and strict logits our primary gate;
   upstream chose fp16 sums by default (`FNX_RING_F32` for fp32, ~30% slower on two cards) and a
   statistical exactness bar. Our B24 compressed ring stayed opt-in and only partly recovered the
   gap.
6. **Quant/model choice.** We committed to the native MXFP4 trunk and never added Q4_K_M support
   (Q6_K expert-down missing). Upstream moved to Unsloth UD-Q4_K_XL (52 GB, dense Q8_0 + MXFP4
   experts) with a Q8_0 MTP draft, which fits 2 cards with room for drafts/cache and matches
   their loader contract tests.

## What to do next time (lessons for the next port)

1. **Price the integration shape before writing kernels.** Spend the first day reading the shared
   Engine's lanes/windows/graphs/cache/front APIs and building a thin model backend (the way
   `nano_*` did: ~3k lines) before considering a parallel engine. A standalone engine is a
   maintenance fork, not a PR; the maintainer will choose the shared-engine integration even if
   your standalone kernel is a few percent faster. If a parallel engine is ever the only option,
   agree on that with the maintainer before investing weeks in it.
2. **Target the real landing requirements from day 1**: the maintainer's production card count
   (3 cards), other supported counts (2/4/6/8), batched lanes, conversation cache, vision and the
   front end. Our fused exchange was written for `nc == 2`; 3-card fell back to a host sum and
   multi-lane/vision were never wired.
3. **Do not reject speculation on a bad prototype.** Our MTP rejection used the prefill rows path
   as the verifier (18–30 ms/window), ran the full 262k-vocab head per draft step (~0.95/1.31 ms)
   and had no draft Q8_0/Q4_0 support, graphs or batched lanes. Upstream's shipped path reuses
   window graphs/lanes, Q8_0 MTP with quantized draft experts, and lookup; it reaches 490–503
   tok/s on a two-card code edit. Before declaring a draft source dead, measure with the cheapest
   verifier and the cheapest draft head the engine can provide, and check draft acceptance by
   position/workload.
4. **Choose the quant the ecosystem ships.** Unsloth's UD-Q4_K_XL (dense Q8_0 + MXFP4 experts)
   plus Q8_0 MTP was the tested combination; our native MXFP4 trunk locked us out of Q4_K_M
   (Q6_K expert-down missing) and made draft experiments harder. Support the published contract
   layouts (`data/nano-layout/*.txt`) and run the contract test against them.
5. **Separate the exactness bar from the speed gate.** Bit-identical f32 sums were our primary
   gate; on two cards fp32 costs ~30% of decode versus fp16 pairs, and upstream admits fp16
   default against a llama.cpp CPU-vs-CUDA KL/top-1 bar while keeping `FNX_RING_F32=1` for exact
   work. Keep a strict bit-identical recipe as a tool, but don't let it be the only accepted
   output mode for optimized paths.
6. **Reuse the serving surface.** We built our own protocol while the shared front end already
   had the chat template, tool calls, thinking budgets, sampling defaults, conversation cache,
   prefix pages and vision. Kernel time is only one row of the scoreboard — served tok/s and
   feature coverage decide adoption.
7. **Watch upstream while you port.** PR #48 integrated Nano into the shared engine the same day
   and merged two minutes before PR #43 closed. Sync/inspect `origin/main` daily; if an upstream
   integration lands, compare and pivot immediately instead of continuing a parallel loop.
8. **Keep the negative results and measurements.** The playbook, roofline numbers, tile/ring/
   attention/wy kernel findings and strict gates in this archive are still reusable evidence
   for the shared engine (even though the standalone engine itself is retired).

## What survives

All measurements, negative results, the agent playbook (`docs/port-playbook.md`), the strict
bit-identity gate recipe, B24 ring, GDN WY rewrite, MoE tile epilogue/ring fusions, attention
decode work and the per-kernel numbers remain in this archived fork branch and can be mined for
the shared engine. Fork `main` tracks upstream `main` (a93a132, PR #48); this branch is the
standalone engine archive at tag `chonk-archive-2026-12-19`.
