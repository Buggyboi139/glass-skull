# Jacobian Lens — new Glass Skull workspace tab (full patch incorporation)

> **HANDOFF / PROGRESS TRACKER** — update the checklist below as phases complete.
> Started 2026-07-12 by Claude (Fable). If you are picking this up mid-stream:
> read this whole doc, then `git status --short` (there are PRE-EXISTING
> uncommitted benchmark-feature changes in main.py / activation_graft.py /
> smoke_check.py etc. that are NOT part of this work — do not revert them),
> then continue at the first unchecked box.
>
> Reference clone of jlens-gguf (for math/source cross-checks) was used from a
> session scratchpad; re-clone to a temp dir if needed:
> `git clone --depth 1 https://github.com/igorbarshteyn/jlens-gguf /tmp/jlens-gguf-ref`

## Progress

- [x] **P2a** `glass_skull/jacobian_lens.py`: lens GGUF I/O (jlens-compatible), ridge solve, lens store, corpus loader, heatmap frame, intervention payload builders
- [x] **P2b** `glass_skull/llama_client.py`: lens/fit client wrappers, capability probes, `trace_glass_prompt` lens field, `apply_chat_template_messages`
- [x] **P2c** `tests/test_jacobian_lens.py` green; `requirements.txt` + `run_glass_skull.sh` gain `gguf`
- [x] **P1a** patch: final-residual capture (pseudo-layer `n_layer`) in 7 arch files + context resize + trace range checks
- [x] **P1b** patch: `src/llama-lens.{h,cpp}` loader + `llama_glass_lens_*` API in llama-ext.h (+ CMakeLists entry)
- [x] **P1c** patch: lens readout compute (one-off sched graph: J matmul + model norm/head/softcap tail)
- [x] **P1d** patch: `/glass-skull/lens` GET/POST/DELETE + `/glass-skull/lens/direction` + `/glass-skull/lens/readout` (vectors-in top-k-out, for graft-through-lens) + router proxies
- [x] **P1e** patch: trace `lens` request field -> per-row `lens_top_tokens`/`lens_hidden`/`lens_logits`; capability block `capabilities.jacobian_lens`
- [x] **P1f** identity-lens curl verification on small model (lens top-1 at pseudo-layer == server argmax)
- [x] **P3** patch: fit session (begin/accumulate/finalize/abort ops on `/glass-skull/lens/fit` + binary `GET /glass-skull/lens/fit/matrix`); numpy-vs-server Gram validation on tiny model
- [x] **P4** python: `fit_lens` driver + lens store wiring + Fit UI expander
- [x] **P5** patch: `project_out` steering mode in `build_activation_delta` + schema parse + capability + hit flag; curl ablation check
- [x] **P6** main.py tab: deck_tabs entry, init_state/PERSISTED_UI_KEYS/invalidation, `render_jacobian_lens_section` (lens bar, fit expander, chat oracle, Plotly heatmap w/ on_select, intervention builder)
- [x] **P7** hardening: patch regen (`git add -N` new files in managed checkout, then `git diff <pinned> > patches/llama.cpp-glass/0002-glass-skull-jacobian-lens.patch`), fresh `setup_llama_cpp_glass.py` re-apply check, `pytest tests -q`, `smoke_check.py`, compileall, 26B end-to-end
- [x] **P8** opt-in enhancements (each skippable): deliberately deferred; keep the existing Micro/Graft/Chat surfaces unchanged until the core Jacobian workspace has real usage feedback
- [x] CLAUDE.md + LLM.txt notes

### 2026-07-12 continuation checkpoint (Codex)

- Reconciled the stale checklist against the worktree. P2a/P2b/P2c were already implemented by Fable; installed `gguf` into `.venv` and verified `tests/test_jacobian_lens.py`: **15 passed**. Full Python suite before managed-server edits: **151 passed**. `smoke_check.py` had one stale pre-existing benchmark fixture assertion (`sample_qa.jsonl`); changed it to tracked `ai2_arc_challenge_test.jsonl`, then smoke passed.
- P1a implemented test-first in `managed/llama.cpp-glass`: added `test_glass_skull_trace_final_residual`, confirmed current binary returned 400 for pseudo-layer 40, changed context output storage to `n_layer + 1`, captured the final residual in all seven patched graph architectures, relaxed trace bounds, and labeled rows `resid_final`. Rebuilt and verified against local Qwen3.6 35B: **1 passed**.
- P1b is **in progress, not yet verified**. Added `src/llama-lens.{h,cpp}`, C API declarations/definitions, CMake entry, CPU-buffer GGUF loader/metadata/shape validation, server lens state, serialized GET/POST/DELETE tasks and routes (including router proxies), and `test_glass_skull_lens_attach_and_detach`. `llama-server` builds successfully. The first green runtime test was blocked before execution because the Codex localhost escalation was rejected after the usage/approval limit was reached. Do not mark P1b complete until that test passes.
- Resume command after starting the rebuilt server on port 8080: `cd managed/llama.cpp-glass/tools/server/tests && DEBUG_EXTERNAL=1 PATH=/home/dsmason321/repos/glass-skull/.venv/bin:$PATH ./tests.sh unit/test_glass_skull.py::test_glass_skull_lens_attach_and_detach -q`. The local 35B server was stopped cleanly at checkpoint.
- No P1c/P1d readout, P1e lens trace fields/capability block, P3 fit accumulator, P5 project-out runtime, P6 Jacobian UI, P7 patch regeneration, or P8 lens enhancements have been implemented yet. Existing `main.py` changes remain the pre-existing benchmark/chat work, not P6.

### 2026-07-12 completion checkpoint (Codex)

- P3 fit sessions are implemented and verified end-to-end. The accumulate route crash was fixed by using a dedicated response reader for its preparation task. The contract test checks session guards, finalization, binary Gram/Cross transport, exact Gram agreement, and cross-matrix orientation against an independent trace (with nondeterministic MoE/Vulkan final-residual tolerance).
- P5 project-out is implemented in the direct activation graph. Same-layer vectors are Gram-Schmidt orthonormalized, gated by token scope, applied as `h - Q(Q^T h)`, capability-advertised, width/layer validated, and emitted as `project_out` hook events. The focused lens/direct-steering regression group passed (11 tests).
- P4/P6 are wired into the new Jacobian Lens workspace: fingerprinted lens picker, attach/detach, fit form, sample corpus, persisted controls, isolated chat, automatic lens trace, Plotly selection, and steer/suppress/ablate interventions. Streamlit AppTest renders the workspace without exceptions.
- P7 patch file `0002-glass-skull-jacobian-lens.patch` was regenerated from the managed checkout and cleanly applied after `0001` at pinned commit `73618f27a...` in a temporary clone.
- Independent review found and prompted fixes for true f32 storage/budgeting, the environment-configurable fit cap, optimized GGML Gram/Cross matmuls (threaded scalar fallback for explicit f64), position-window-aware cell limits, final-row intervention blocking, per-layer band directions, and fresh capability gating. Post-fix verification: managed contracts **20 passed**, Python **151 passed**, Gemma-4 26B focused contracts **7 passed**, smoke/compileall/launcher syntax passed, and regenerated `0002` applied cleanly after `0001` in a fresh pinned clone. Streamlit AppTest rendered the new workspace without exceptions; real Playwright inspection was unavailable because Node/npx is not installed.

## Context

Add the Jacobian Lens technique from [jlens-gguf](https://github.com/igorbarshteyn/jlens-gguf) as a fourth top-level workspace tab: a **chat oracle** whose replies can be read through a per-layer lens (layer x position "what is the model saying here" heatmap) and steered/ablated live. Decisions made with the user:

- **No second server.** jlens's standalone `jlens-server` binary exists only because vanilla llama.cpp exposes no activations; our glass patch already does. The lens is **fully incorporated into the llama.cpp glass patch**: lens GGUF loading, lens readout at every detail level, fit-statistic accumulation (the full vector map never crosses HTTP), and a new **project-out (ablation)** steering mode.
- **jlens-gguf is not a runtime dependency.** Lens files stay byte-compatible with their format so `python -m jlens_gguf inspect/convert-pt` interop works. We add only `gguf>=0.10` (the official llama.cpp pip package, numpy-only — the same one jlens uses for I/O).
- **Integrity preserved, heighten only where applicable.** Existing contracts and the three current tabs behave identically when lens features are unused; everything is capability-gated via `/glass-skull/info`. Opt-in enhancements to existing pieces come last (P8) and are individually skippable.

## Verified reference math (read from jlens source, not summaries)

- **Lens file** (`jlens_gguf/lens.py`): kv `general.architecture="jlens"`, `jlens.format_version=1`, `jlens.d_model` u32, `jlens.n_prompts` u32, `jlens.target_layer` i32, `jlens.source_layers` arr i32, `jlens.fit_method` ("jacobian"|"regression"|"identity"), `jlens.base_model` str (optional), `jlens.h_rms` arr f32 (optional, ordered like source_layers, = mean ||h|| per layer). Tensors `jlens.J.{layer}` [d,d] F16 (numpy row-major, semantics `h_hat = J @ h`), optional `jlens.b.{layer}` [d] F32. **ggml view**: the loaded J tensor has ne=[d_in, d_out], so `ggml_mul_mat(J, x)` computes `J @ h` directly; the direction op needs the transpose.
- **Fit** (`jlens_gguf/fitting.py::fit_regression`): per prompt, tokens truncated to `max_seq_len=128`, valid positions = `[skip_first, len-1)` with **`skip_first=16`** (attention sinks), final position dropped. Accumulate per source layer: `sxx += X.T@X`, `sxy += X.T@Y`, `sx += X.sum(0)`, `h_ss += (X*X).sum()`; shared `sy += Y.sum(0)`, `n_samples += rows`. Solve per layer (affine default): `cxx = sxx - n*outer(mx,mx)`, `cxy = sxy - n*outer(mx,my)`, `lam = ridge * trace(cxx)/d` (ridge=1e-4), `At = solve(cxx + lam*I, cxy)`, `A = At.T`, `b = my - A@mx`. `h_rms[l] = sqrt(h_ss/(n*d))*sqrt(d)` (mean L2 norm). Gram dtype default f64; f32 supported to halve memory; band fitting + `JacobianLensGGUF.merge` (n_prompts-weighted mean) for memory-bounded multi-pass.
- **Readout** (`jlens_gguf/readout.py`, `model_reader.py`): `lens_logits = softcap(W_U @ final_norm(J_l@h + b_l))` — i.e. EXACTLY the model's own graph tail (rms norm w/ eps, * gamma, head matmul, optional softcap). Final layer reads out with J=I == model's own distribution (our correctness anchor). **Lens vector** `v_t = J_l.T @ (gamma * W_U[t])`, unit-normalized. **Ablation**: Q = orthonormal basis (QR) of stacked unit lens vectors; `h -= Q @ (Q.T @ h)`. **Steer**: `h += alpha * h_rms[l] * v_hat_t` (alpha in units of the layer's typical residual norm). jlens also has a rank-2 "swap" mode (out of scope v1; our project_out design leaves room for a future lowrank mode).
- **Stream mapping**: jlens fits on layer OUTPUTS (`l_out-l`); our capture exposes layer INPUTS (`t_layer_inp[l]` = resid_pre) — same stream family shifted by one (`l_out(l) == resid_pre(l+1)`). We fit sources on OUR resid_pre coordinates (what our map/steering already use) and target = **pseudo-layer `n_layer`** = residual entering `output_norm` (added by P1a). `jlens.target_layer` in our files = that pseudo index; `jlens.base_model` records the model file basename.

---

## Part A — llama.cpp patch extension (`managed/llama.cpp-glass`, new patch file `patches/llama.cpp-glass/0002-glass-skull-jacobian-lens.patch`)

The managed checkout is a private fork (upstream AGENTS.md exempts private forks; follow its code standards: ASCII only, concise comments, blend in; never push/PR upstream). Backward compatibility is a hard requirement: no existing endpoint/payload behavior changes when lens features are unused.

### A1. Final-residual capture (pseudo-layer `n_layer`)
- `src/llama-context.cpp:75`: resize `cparams.embeddings_layer_inp` to `n_layer + 1` (sizing/carving/extraction loops at 2163/2235/2291 iterate the vector and pick it up automatically; `t_layer_inp` is already `LLAMA_MAX_LAYERS`-sized).
- Each of the 7 patched arch files (gemma4, llama, openai-moe, qwen3, qwen35, qwen35moe, qwen3moe): one line `res->t_layer_inp[n_layer] = cur;` immediately before the final `build_norm(..., model.output_norm, ...)` (e.g. `src/models/gemma4.cpp` ~407).
- Server: relax layer range checks from `< n_layer` to `<= n_layer` in `begin_glass_trace` (server-context.cpp:1458) and the trace handler validation (~5981). Rows report `stream: "resid_final"` for the pseudo index.

### A2. Lens object load/attach (new `src/llama-lens.{h,cpp}`, API in `src/llama-ext.h`, add to `src/CMakeLists.txt`)
`llama_glass_lens_load(model, path, err, err_len)` / `_free` / `_n_layers` / `_has_layer` / metadata getters. Mirrors `llama_adapter_cvec::init` (`src/llama-adapter.cpp:121+`, already patch-touched): `gguf_init_from_file`, validate `general.architecture=="jlens"` and `jlens.d_model == n_embd`, load `jlens.J.{l}` (f16) + optional `jlens.b.{l}` into a **CPU backend buffer** (~58 MB/layer at d=5376; sched puts the small `J·h` matmul on CPU, the big `W_U` matmul stays on the GPU where `model.output` lives).

### A3. Lens readout compute (`llama_context` method, one-off sched graph)
`llama_glass_lens_compute(ctx, lens, il, h[n_cells][d], n_cells, out_logits?, out_hidden?)`: follows the `process_ubatch` pattern (`llama-context.cpp:1387-1430`: sched_reset -> build -> alloc -> set inputs -> compute). Graph: `X -> ggml_mul_mat(J_il, X) (+b)` -> tap `out_hidden` -> `ggml_rms_norm(f_norm_rms_eps)` -> `ggml_mul(output_norm)` (+bias if present) -> `ggml_mul_mat(model.output ?: model.tok_embd, .)` -> softcap iff `hparams.f_final_logit_softcapping > 0` (mirror `gemma4.cpp:427-430`). `il == n_layer` skips the J matmul (identity — the exact-final sanity anchor). Chunk <=32 cells internally (n_vocab~260k => ~33 MB f32 logits/chunk).
`llama_glass_lens_direction(ctx, lens, il, token, out[d], unit)`: `ggml_get_rows(output ?: tok_embd, [token])` -> `ggml_mul(output_norm)` -> `ggml_mul_mat(cont(transpose(J_il)), .)` -> CPU normalize. Verify mul_mat operand orientation while implementing (J ne=[d_in,d_out] => mul_mat(J,x)=J@h).
**Top risk:** ad-hoc graphs on `ctx->sched` between decodes inside `update_slots` (sched is reset per graph anyway). Mitigation if fragile: a second `ggml_backend_sched` over the same backends, created at lens-attach. Prototype first in P1.

### A4. Server lens state + endpoints (`tools/server/server-context.{cpp,h}`, routes in `server.cpp` ~200-204 + router proxies ~172-176)
- State on `server_context_impl`: `llama_glass_lens * glass_lens; std::string glass_lens_path;` reset on model reload/destroy. Attach/detach serialized through the task queue like `POST /glass-skull/steering`.
- `GET/POST/DELETE /glass-skull/lens` (status / attach `{path}` with d_model validation / detach).
- `POST /glass-skull/lens/direction` `{layer, token_id, unit}` -> `{vector: [d floats], piece}` (~60 KB JSON).
- `POST /glass-skull/lens/readout` `{layer, vectors: [[d floats]...], top_k}` -> top tokens per vector (<=64 vectors/request) — used by tests and the P8b graft-through-lens expander.
- **Trace extension** (shares ALL existing capture plumbing): optional request object `lens: {"top_k": 5, "return": ["top_tokens"|"logits"|"hidden"], "position_start": 0, "position_end": -1}` on `POST /glass-skull/trace`. Plumb via `glass_trace_params` (`server-task.h:161`). In `send_glass_trace` (server-context.cpp:2909; rows complete, ctx-owning thread) group rows by layer, call `llama_glass_lens_compute`, attach per row: `lens_top_tokens` `[{id, piece, prob, logit}]` (probs via logsumexp; pieces via `format_response_glass_skull_token_piece` :5274); full `lens_logits`/`lens_hidden` only when explicitly requested. `include_vectors` stays independent (raw vectors remain fully available); when off, vectors are kept internally for lens math and dropped before serialization. Requesting `lens` with no lens attached -> clear error. Server hard-caps lens cells per request (16384) with a clear error; client knobs = layer stride + position window.

### A5. Server-side fit accumulation (full vector map stays in-process)
- Session struct on `server_context_impl` (single active session, guarded): `{id, layers[], skip_first=16, max_positions=128, accum dtype flag, per-layer f64/f32 gram[d*d]+cross[d*d]+sx[d]+h_ss, shared sy[d], n_samples, n_prompts}`.
- `POST /glass-skull/lens/fit` ops:
  - `begin` `{layers, skip_first, max_positions, accum_dtype}` -> `{session_id, estimated_bytes}`; reject if active session exists or estimate exceeds `GLASS_SKULL_LENS_FIT_MAX_GB` (default 12). f64 gram+cross = 462 MB/layer; f32 = 231 MB/layer. Default: f32 + ~16-24 strided layers (~4-6 GB); denser coverage via band sessions merged client-side (jlens `merge` semantics).
  - `accumulate` `{session_id, prompt}` — internal `SERVER_TASK_TYPE_GLASS_LENS_FIT` task reusing the trace capture path with `layers ∪ {n_layer}`; per completed prompt compute `X^T X` / `X^T Y` per layer via one-off **ggml CPU** matmuls (~1 s/prompt at 20 layers) and add into accumulators (drop first `skip_first` positions and the final one, cap `max_positions`). Returns `{n_positions_used, n_samples_total}` for progress.
  - `finalize` -> small JSON `{layers, d, n_samples, n_prompts, sx per-layer, sy, h_rms per-layer}`.
  - `abort`; session auto-dropped on model reload.
- `GET /glass-skull/lens/fit/matrix?session_id&layer&kind=gram|cross` -> binary `application/octet-stream` f32 row-major `[d,d]` + headers `X-Glass-Dims`, `X-Glass-Dtype` (`server_http_res` supports arbitrary content_type, `server-http.h:20-23`). 115 MB/layer, ~1-2 s localhost. Verify router proxy passes octet-stream + query strings (fallback: base64-in-JSON).
- **Ridge solve stays in Python** (decision): no LAPACK in-tree; numpy solves each layer in seconds in f64 regardless of accumulation dtype; Python must exist anyway for GGUF write + corpus driving.

### A6. Project-out (ablation) steering mode
- Payload (backward-compatible new key inside existing `glass_skull.direct_activation_steering`): `"project_out": [{"layer": L, "vector": [d floats]}]` (multiple entries per layer allowed). Parse in `server-schema.cpp` beside `parse_direct_activation_target_object` (~198); validate layer + width == n_embd; reject >16 project-out layers per request.
- Runtime: projections added to `llama_activation_delta_runtime`; `llama_set_activation_delta` (`src/llama-ext.h`) gains projection args (patch-local API; callers at server-context.cpp ~1156 + clear path ~1354). Version bump forces graph rebuild via `can_reuse` (graph.cpp:1093).
- Graph, in `build_activation_delta` (graph.cpp:1303) non-dense branch — ONE new `[n_embd, K]` input per project-out layer (same class as `bias_vec`), REUSING the existing shared `[1, n_tokens]` gate (respect lazy creation :1324); V rows orthonormalized (Gram-Schmidt/QR) in `set_input` so multi-direction removal is exact:
  `dots = mul_mat(V, cur)` [K, n_tokens] -> `mul(dots, gate)` -> `proj = mul_mat(cont(transpose(V)), dots)` -> `cur = sub(cur, proj)`.
- Hits: record into existing `state->hits` with a mode marker mirrored into the response `hook` JSON.
- Capabilities: `direct_activation_steering.project_out = {supported, form: "per_layer_vector", orthonormalized: true, max_layers: 16}` and `capabilities.jacobian_lens = {supported, attached, fit: {supported, max_bytes}, readout_detail: ["top_tokens","logits","hidden"], final_residual_layer_id: n_layer, lens_format: "jlens-gguf-v1"}`.

### A7. Build/patch mechanics
- Contract tests in `tools/server/tests/unit/test_glass_skull.py` (existing patched file): lens attach/detach lifecycle, d_model mismatch rejection, identity-lens invariant, lens/readout vs numpy, fit-session guard + binary matrix shape, project_out parse + behavior change.
- Rebuild: `cmake --build managed/llama.cpp-glass/build --target llama-server -j` (or full `python scripts/setup_llama_cpp_glass.py`; pinned commit at top of that script).
- Regenerate as a second patch file (`git add -N` the new `src/llama-lens.{h,cpp}` first so `git diff` sees them): `cd managed/llama.cpp-glass && git diff <pinned> > ../../patches/llama.cpp-glass/0002-glass-skull-jacobian-lens.patch` — BUT note the existing 0001 patch is regenerated from the same diff; decide at P7 whether to split by path (`git diff <pinned> -- <lens files>`) or regenerate 0001 to its current state and put all lens work in 0002. The setup script globs `*.patch` sorted.

## Part B — Python (`glass_skull/jacobian_lens.py` new, `glass_skull/llama_client.py` additions)

`llama_client.py`: `jacobian_lens_supported` / `steering_project_out_supported` capability probes (pattern: `direct_activation_steering_supported`; Python REFUSES to send `project_out` to old servers — never degrade silently); `get_lens_status` / `attach_lens` / `detach_lens` / `lens_direction` / `lens_readout`; `lens_fit_begin/accumulate/finalize/abort`; `lens_fit_matrix` (binary GET -> `np.frombuffer(..., np.float32).reshape(d, d)`); `trace_glass_prompt` gains `lens: dict | None = None` through `_glass_trace_payload` (:543); `apply_chat_template_messages` (full-conversation variant of :731). NOTE: trace never generates — the client's `max_new_tokens` trace arg is vestigial; the oracle traces prompt+reply text.

`jacobian_lens.py` (UI-free, client fns dependency-injected like `activation_graft.build_concept`):
- Paths `data/jlens/lenses/<fingerprint>/`, `data/jlens/corpus/` + tracked `sample_corpus.txt` (~120 varied paragraphs >=400 chars). `model_lens_fingerprint(model_path, embedding_width)`; manifest sidecar JSON per lens (`{model, model_path, d_model, layers, ridge, corpus, n_prompts, created_at}`).
- `write_lens_gguf` / `read_lens_gguf` via the `gguf` pip package, jlens schema exactly (see verified reference above); `identity_lens(...)` helper for tests/P1 verification.
- `ridge_solve(gram, cross, sx, sy, n, ridge)` (centered, f64); `fit_lens(...)` driver: begin -> accumulate per prompt (progress cb) -> finalize -> per-layer matrix fetch + solve -> write GGUF + manifest -> abort on any failure. `load_corpus_file(path, n_prompts, min_chars=400)` (blank-line blocks, jlens parity); `default_fit_layers(n_layer, stride)`.
- `heatmap_frame(trace_payload)` -> arrays for Plotly (layers, positions, pieces, top-1 prob z, hover top-k strings).
- Intervention builders: `steer_payload_from_direction(layer, vector, strength, resid_norm, token_scope)` reusing graft sizing rules (`NORM_COVERAGE_TARGET` 95% + `RESID_APPLY_FRACTION`, `activation_graft.py:490-558` shape); `ablate_payload(...)` -> `project_out` entries; `merge_interventions(...)` -> combined payload for `chat_completion`; raises if project_out unsupported.

## Part C — Tab UI (`main.py`)

- `deck_tabs` (:3515): add `"jlens": "Jacobian Lens"`; branch -> `render_jacobian_lens_section(model_meta, local_glass_info)` + `render_settings_expander`. Tab isolation per CLAUDE.md.
- `init_state()` (:158): `jlens_chat_messages: []`, `jlens_interventions: []` (`{kind: steer|suppress|ablate, layer, token_id, piece, strength, vector}`), `jlens_active_lens: ""`, `jlens_last_trace: None`, `jlens_selected_cell: None`, knobs (`jlens_top_k=5`, `jlens_layer_stride=2`, `jlens_position_window=48`, `jlens_fit_prompts=100`, `jlens_fit_stride=3`, `jlens_fit_ridge=1e-4`, `jlens_fit_corpus="sample"`, `jlens_intervention_strength`, `jlens_auto_trace=True`). Knobs only -> `PERSISTED_UI_KEYS`. Model-change invalidation (~:940-983): clear lens/interventions/trace/messages.
- `render_jacobian_lens_section`: (1) capability gates with FRESH `get_glass_info` at action time (the `_fetch_graft_glass_info` lesson); no capability -> rebuild hint, plain chat still works; no lens for fingerprint -> fit CTA. (2) Lens bar: picker via `ensure_widget_choice` + Attach/Detach + server status echo. (3) Fit expander: corpus/prompts/stride/ridge form, `with st.status(...) as status: fit_lens(..., progress=status.write)` (concept-build pattern :2878-2896), auto-attach. (4) Chat oracle: clone of `render_graft_chat_section`/`_send_graft_chat_message` (:3301/:3137), own keys, interventions banner + per-reply caption, graft-chat budgets (512 tokens / 24 messages), `chat_store.save_chat` persistence (first consumer). After each reply (if auto-trace + lens attached): `apply_chat_template_messages` + reply text -> `trace_glass_prompt(layers=strided incl n_layer, with_pieces=True, include_vectors=False, lens={top_k, position_start: -window})` -> `jlens_last_trace`. Layer count from TOP-LEVEL `layers` of live info. (5) Heatmap: `go.Heatmap` (x=position w/ piece labels, y=layer with resid_final top row, z=top-1 prob, customdata=top-k hover), `st.plotly_chart(on_select="rerun", selection_mode="points")` -> `jlens_selected_cell` (verify installed Streamlit supports on_select; fallback two-selectbox picker; consult dataviz skill). (6) Intervention builder: selected cell's top-k tokens with Steer + / Suppress - / Ablate buttons -> `lens_direction` -> append to `jlens_interventions`; ablate offers layer-band control, disabled with tooltip when unsupported; active list w/ strength sliders + remove + clear all.

## Part D — Existing-piece enhancements (P8; all opt-in, additive, individually skippable; reuse the same plumbing)

1. **Graft project-out mode** (8a): `activation_graft.py` `MODE_LABELS` gains `"project_out"`; `steering_payload_from_concept` emits `project_out` per-layer unit vectors in that mode; shown only when supported; default mode unchanged.
2. **Concept-through-lens** (8b): post-build expander in graft tab reads each layer's concept vector via `POST /glass-skull/lens/readout` -> per-layer top tokens; low top-1 prob flags a miscalibrated band. Display-only.
3. **Micro map lens labels** (8c): default-off persisted toggle `map_lens_annotations`; run-section trace adds the `lens` field; compact per-layer top-1 strip under the map (NO canvas/JS changes).
4. **Graft-chat lens popover** (8d): "Lens" button beside the benchmark popover; windowed trace + same heatmap helper on the last exchange.

## Part E — Dependencies, tests, verification

- `requirements.txt` + `run_glass_skull.sh::requirements_available()`: add `gguf`.
- `tests/test_jacobian_lens.py`: ridge recovery on synthetic `Y = AX + b + eps` from accumulated stats (f32 + f64 bounds); lens GGUF roundtrip incl. metadata; payload builders + capability-gate raises; heatmap_frame from fake payload; lens store with tmp `GLASS_SKULL_DATA_DIR`.
- `smoke_check.py`: fit driver with stubbed client fns; degrade paths.
- End-to-end: rebuild -> `curl /glass-skull/info | jq .capabilities.jacobian_lens` -> identity-lens anchor (lens top-1 at pseudo-layer == server argmax; `lens_hidden == J@h+b` vs numpy from raw vectors) -> fit on `A-gemma-4-26b-assistant-Q4_W.gguf` (307 MB, via `LLAMA_MODEL_PATH`; assistant GGUFs are filtered from router presets) -> then 26B (stride 3, <=24 layers) -> tab flow: chat -> heatmap -> select cell -> Ablate top-1 -> resend -> changed output -> degrade check vs unpatched binary -> `python -m pytest tests -q`, `python smoke_check.py`, `python -m compileall main.py glass_skull scripts smoke_check.py`, `bash -n run_glass_skull.sh`.

## Known unknowns to settle while implementing

- Ad-hoc sched graph safety (A3 risk + mitigation) — prototype first in P1.
- Exact output-head tensor per arch (`model.output` vs tied `tok_embd`, extra logit scale) — read each of the 7 graph tails; the identity-lens invariant catches mismatches mechanically.
- Router proxy octet-stream + query-string passthrough for fit-matrix GET (P3; fallback base64-in-JSON).
- Streamlit `plotly_chart(on_select=...)` availability in the venv's installed version (P6; fallback selectboxes).
- Patch-file split strategy for regen (A7 note) at P7.
