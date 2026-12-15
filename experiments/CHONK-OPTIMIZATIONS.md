# Chonk optimization backlog

This is the living decision log for native KDA Chonk on MI300A; update the status, evidence, and next decision in each row after a result.
Use [PERFORMANCE.md](PERFORMANCE.md) for measurement policy and [EXPERIMENTS.md](EXPERIMENTS.md) for run recipes and historical results.

## Control

[Job `801165`](../artifacts/investigations/chonk-primus268-image-ab/README.md#first-standalone-warm-result-801165) is the standalone warm reference: 16 nodes / 64 MI300As, **1,676.42 tokens/s/GPU (156.37 s/update)** over updates **11–26** and **1,665.12 (157.43 s/update)** over **45–60**.
It used signed Megatron and FLA, Primus 26.8 image `c6430be1510f…`, S4096/MBS2/GBS4096, normal histogram routing, and PP4/VPP2/EP16.
Do not treat it as a matched image speedup or a resolution of the failed image parity check.
Use fixed-seed **forced-balanced routing** by default in Chonk performance benchmarks; non-forced routing is an explicitly justified exception, not another arm of an optimization comparison.
`801165` remains historical normal-routing context, not a matched control for the forced-balanced series.

The [highest standalone forced-balanced screen](EXPERIMENTS.md#fused-weight-gradient-standalone-warm-result), `808116`, used saved CE statistics and fused FP32 wgrad on `febe20685c79` and measured **2,037.39 tokens/s/GPU** over **11–26** on 64 MI300As.
The prior saved-CE result `807665` measured **2,031.07**; the **0.31%** difference between these standalone runs does not establish a repeatable speedup.
Neither result replaces `806167` in the matched 20-vs-24-SM comparison or resolves image parity.

Hold stock blocking batched PP, eager RCCL, `NCCL_P2P_DISABLE=0`, CXI, EP/grad-reduce overlap, delayed wgrad, and the current lifetime protections fixed except for the single change under test.
Preserve native E4M3FNUZ in the six expert GEMMs and forward dispatch, BF16 resident weights and reverse communication, and FP32 main gradients, expert wgrad, and router-probability gradients.
Keep profiling separate from uninstrumented throughput, and retain every sample in the matched warm 11–26 and 45–60 windows.

## Backlog

| ID | Opportunity | Status and next decision |
|---|---|---|
| 1 | **Width-3584 RMSNorm** | **Low priority as a standalone kernel.** [Historical attribution](#1-width-3584-rmsnorm) found a small general-kernel share on Primus-based image 910. Confirm it in the stage/EP profile rather than allocating a dedicated run. |
| 2 | **Pipeline stage and virtual-chunk balance** | `10/10/12/10` won the [matched layout screen](#2-pipeline-stage-and-virtual-chunk-balance). PP3 still had the longest median host call in the bounded profile. No generic layout sweep or VPP4 rerun. |
| 3 | **UCCL EP dispatch/combine** | [Component screens](#3-uccl-ep-tuning-knobs) found no chunk winner; the matched training screen measured **+2.14%** at 24 SMs. PP3's forward notification kernel usually starts near host submission but accumulates **0.864 s** of GPU activity per sampled window. Cached backward dispatch also has local queue delay. The capture cannot split remote readiness from in-kernel protocol progress. |
| 4 | **Async pipeline P2P** | Old variants parked: async batching failed training parity, stock unbatched overlap slowed the partial window and OOMed, and stream-wait-only OOMed before parity finished. Review a new design with producer/consumer ordering, storage lifetime, and final drain; consider directional communicators independently only when the trace justifies them. |
| 5 | **LM head and cross-entropy** | Keep 512-token chunking (isolated incremental peak **9.24→4.06 GiB**) and dgrad `76348`. The [direct FP32 accumulation screen](#fused-lm-head-weight-gradient-plan) won **11/12** whole-head pairs with unchanged peak memory, but its **0.80%** paired median reduction missed the **3%** gate. Keep the existing wgrad path. |
| 6 | **Less recomputation** | Marked replay outside the head used **0.710 s** per sampled PP3 window, including **0.221 s** for the FC1 replay GEMM and **0.072 s** for local post-combine replay. These two rollback arms need no source change; check each separately before spending full-layout memory. See the [replay test plan](#replay-test-plan). |
| 7 | **Exact-shape GEMMs** | Keep the bitwise-checked FC2 `1920→2048` padding. The three FC2 GEMM families each occupy **0.104–0.132 s** per sampled PP3 window. Inspect the measured head/dense path before reopening expert-kernel tuning. |
| 8 | **KDA and global attention** | Attribute short-convolution backward, recurrence, and packing separately. Consider convolution-copy removal or internal `11036→11040` stride padding without changing model/checkpoint shapes. Treat head-dim-128 Q/K norm as its own experiment, and require an actual kernel change for global attention. |
| 9 | **SSSGLU, routing, and permutation** | Preserve routing decisions and FP32 probability gradients. Resolve the earlier weighted SSSGLU compiler-specialization failure before timing. Keep the unproven output-gate fusion parked. |
| 10 | **Optimizer, accumulation, and launches** | Measure `md_decoupling`/Muon, grad-reduce drain, and FP32 accumulation adds. Consider workspace reuse or batched same-shape updates before reopening fused accumulation. Consider partial graph capture only if traces expose CPU launch gaps in stable compute regions. |

The [operator follow-up](EXPERIMENTS.md#bounded-ep-lm-head-and-replay-attribution) on `10/10/12/10` at 24 SMs measures EP dependencies, LM-head projection/loss/backward, and replay.
EP has the largest attributed GPU union on PP3, but the capture does not identify an EP parameter to change.
Use the LM-head backward for the next isolated optimization comparison.
Start with the **0.346 s** hidden-state input-gradient GEMM family and compare against its existing TunableOp choice, not an untuned default.
Offline inspection of the pinned image's hipBLASLt 1.4.1 `gfx942` catalog found 309 experimental BF16 NN Stream-K entries with FP32 accumulation.
Entry `84216` uses a `256×128` output tile and reduction depth 64, matching the baseline `76348` tile dimensions; the catalog marks `84216` as Stream-K mode 3 and `76348` as non-Stream-K.
The [descriptor-only result](EXPERIMENTS.md#bounded-ep-lm-head-and-replay-attribution) from `807222.1` confirms runtime support for both IDs at `M=3584, N=512, K=200064` and `lda/ldb/ldc/ldd=3584/200064/3584/3584`, with **28 MiB** required workspace each against the **80 MiB** Torch cap.
The [warm one-MI300A benchmark](EXPERIMENTS.md#bounded-ep-lm-head-and-replay-attribution) `807222.2` measured **1.9448 ms** for `76348` and **1.9613 ms** for `84216`.
Stream-K was slower in all 12 pairs even though both passed the FP32 reference and Torch allocator checks.
Keep `76348` and do not schedule a training screen for `84216`.
The offline wgrad reduction found a median **51.17%** of the GEMM-plus-add activity in the add, with little gap between tile dispatches in typical windows.
The direct FP32 accumulation test kept the same FP32 accumulator, final BF16 gradient cast, and original autograd return path.
Dropping the BF16 partial round trip changes the arithmetic, so the probe used an independent reference rather than requiring the old weight gradient bit for bit.
The whole-head result does not support advancing this candidate.
No recorded head GPU work overlapped EP in these windows.
Keep chunk size, FC2 padding, replay, and the EP runtime fixed.
Keep standalone RMSNorm parked.
Design review for **4** can proceed independently, but this backlog does not authorize a launch.

## Fused LM-head weight-gradient plan

**Change one operation.**
Replace `dw_tile.add_(dlogits_tile.T @ x)` with a GEMM that updates the existing FP32 tile in place.
Keep both operands BF16 and compute `dw_tile += matmul_fp32(dlogits_tile.T, x)` without writing a BF16 or FP32 partial tile.
Keep accumulator zero-fill, tile order, the final BF16 cast, and autograd/DDP unchanged.
Keep saved CE statistics enabled in both arms, along with the same logits replay, 512-token chunk, input-gradient `76348`, and decoder replays.
Do not enable global gradient-accumulation fusion.

1. **Qualify the exact hipBLASLt descriptors.**
   Use pinned Primus 26.8 on `gfx942`, column-major NT, `M=3584`, `N=8192` or `3456`, `K=512`, and `lda/ldb/ldc/ldd=3584/200064/3584/3584`.
   Use BF16 A/B, FP32 compute/scalars and FP32 C/D, `alpha=1`, `beta=1`, and identical C/D pointers.
   Verify the exact layouts, pointer alignments at every tile offset, and in-place support; do not pack `dlogits` for the probe.
   Query a short heuristic list under the verified workspace budget; record algorithm IDs, selected kernels, and scratch sizes for both shapes.
   The existing BF16-output TunableOp rows select rocBLAS and do not apply to this signature.
   **Result:** Step `807222.6` returned eight eligible candidates per shape, all with zero reported workspace.
   This clears descriptor support only; check actual pointer aliasing and keep the two shape shortlists separate.
   If hipBLASLt has no eligible candidate for either shape, check `rocBLAS gemm_ex` with the same precision and aliasing contract before considering a custom kernel.
   Do not silently fall back from the candidate path.
2. **Check correctness and storage on one MI300A before timing.**
   Check both shapes with zero and nonzero starting accumulators, repeated additions across all 16 chunks, and cancellation cases.
   Compare all entries against a bounded tiled FP32 reference and use independent FP64 spot checks where accumulation order or cancellation matters.
   Compare and report the old BF16-partial error against the same references; expect possible wgrad differences, not loss or input-gradient changes.
   Check the FP32 accumulator before the existing BF16 return cast and the returned BF16 gradient after it.
   Verify use on the current Torch stream, including a non-default stream, bounded workspace reuse, and correct lifetimes without an added synchronization in the operation.
   Reject any candidate that allocates a staged partial or packing buffer, or regresses peak memory once all native workspace is included.
   **Result:** Step `807222.7` passed all 32 in-place checks (512 GEMMs) across both shapes and both accumulator cases.
   All 16 IDs remain eligible for the shape screen; this does not establish a speed or peak-memory result.
3. **Time the survivor with saved CE statistics on both paths.**
   Measure paired GEMM-plus-add versus direct accumulation at the two exact shapes; keep only the strongest verified choice for each shape.
   Compare full head forward plus backward on one MI300A with warm caches, 12 counterbalanced pairs, GPU events, synchronized wall time, and every sample retained.
   Advance gate: at least **3% lower paired median whole-head time**, at least **10 of 12** wins, and no peak-memory regression or numerical failure.
   **Result:** Step `807222.8` selected `95991` and `96167` for the full tile and tail, then measured **196.000 vs. 193.885 ms** for the full head.
   The paired median reduction was **0.80%** with **11/12** wins, passing numerics, and unchanged Torch peak allocation.
   Do not pin new IDs or edit the existing TE or Torch tuning tables on this result.
4. **Keep the default; prepare the explicitly requested full-layout screen.**
   The tested pair missed the full-head time gate, so it does not become the default.
   The user requested a standalone 16-node run regardless.
   Keep `95991` and `96167` in a separate load-only CSV for this opt-in path only.
   Prepare one opt-in change in a dedicated worktree on `da176f7e69db`; the user stages, signs, commits, and pushes it.
   Any training screen needs the new committed source's compatible warm cache and separate exact launch approval.
   Use the current PP4/VPP2 `10/10/12/10`, 24 EP SMs, default chunks, and the same 16 pinned nodes; retain both decoder replays and all native precision and transport settings.
   Use ordinary logs for the 26-update screen and report **11–26**; no fit arm, profiling, checkpoint I/O, publication, or cold fallback in timing.
   A claim about a training speedup would need a separately approved matched control with saved CE stats and the old wgrad path, not a CE replay-on arm.
   **Result:** `808116` passed all 26 updates with the restored fused helper and reported **2,037.39 tokens/s/GPU** over **11–26**.
   Keep the fused path opt-in; the standalone **0.31%** difference does not outweigh the component time gate or establish a default change.

## Replay test plan

**Control:** Use the [24-SM warm reference](chonk-vpp2-uccl-ep24-warm26-primus268/experiment.toml) (`806167`), with both MoE replays enabled, `layernorm`, `linear_attn`, `qkv`, and `shared_experts` in the selective recompute list, and stock LM-head backward.
Keep Primus 26.8, signed FLA, PP4/VPP2 `10/10/12/10`, EP16, default EP chunk tuples, fixed-seed forced-balanced routing, delayed wgrad, native FNUZ paths, FC2 padding, and stock blocking batched PP fixed.

**Execution order, 2026-12-15:** Per user direction, take the first two flag-only arms straight to the full 16-node timing screen in step 4, without component GPU or fit runs first.
The first screens use the recorded, same-configuration `806167` control; repeat a winning comparison with a fresh matched control before claiming a repeatable gain.
An early stop is a failed or incomplete screen, not a throughput result.
The separate decoder checks below remain available if a screen fails or before combining changes.

**Result:** `807506` (FC1 off) and `807511` (post-combine off) each logged one finite warm-up update, then ran out of memory before update 2 completed.
The launcher identified PP2 for FC1-off and PP0 for post-combine-off.
Keep both replays enabled at the current layout and memory budget; neither arm reached the 11–26 timing window.

1. **Do the cheap decoder checks first.**
   Remove only `--moe-resident-fp8-fnuz-recompute-fc1` for the FC1 arm; remove only `--moe-recompute-post-combine` for the post-combine arm.
   Use the same signed source for both; neither needs a Megatron patch.
   Reuse the component fixtures at current shapes to check forward and backward parity, FP32 router-probability gradients on the expert path, and the delayed-wgrad count and order.
   Measure extra retained bytes per live forward and incremental backward peak at several live-forward depths; verify the removed replay no longer runs.
   The historical [FC1-off run `774713`](../artifacts/experiment-data/runs/chonk-native-fnuz-eager-performance-fc1-off-i910bfcf936d3/20261203T090745Z-a26ff769/output/slurm.log) was cancelled without a logged update.
   The historical [post-combine-off run `774867`](../artifacts/experiment-data/runs/chonk-native-fnuz-eager-perf-post-combine-off-i910bfcf936d3/20261203T093357Z-9b79de96/output/rank-63.log) logged two finite, unskipped updates before cancellation.
   Neither provides a steady-state result or a memory budget for the current layout.
2. **Gate each decoder arm on whole-node memory before timing.**
   Estimate extra live bytes by stage from the component measurements and the actual VPP2 schedule, not just one forward or the PP3 GPU trace.
   Only plausible arms advance to a separate, brief matched 16-node diagnostic through pipeline fill, the first optimizer step, and update 2 or later.
   Compare rank-level allocator peaks with worst-node `MemAvailable`, local NUMA pressure, and memory outside PyTorch; predeclare the safety margin before candidate runs.
   Reject a variant that fails the margin or the finite-update, parity, or drain checks.
   Audit `qkv`, `linear_attn`, `shared_experts`, and `layernorm` individually by replay activity and retained bytes, even if neither MoE rollback fits.
   Advance only the best time-versus-memory list removals through the same gates, one at a time.
3. **Prototype the loss change independently.**
   Use the dedicated clean Megatron branch `experiment/amd-chonk-head-ce-replay` based on `07e5bd2a4001`, keeping stock as the default.
   For opt-in TP1 loss, retain FP32 per-row statistics and the stable target derivative; do not retain logits or softmax across forward and backward.
   Keep the 512-token chunk, BF16 rounding boundaries, projection replay, `76348` input-gradient choice, and tiled wgrad unchanged.
   Check the forward/replayed BF16 logits, loss, logits gradient, and head input and weight gradients for ordinary, dominant-target, and zero or non-unit upstream gradients.
   Then measure the full forward-plus-backward head and peak allocation on one MI300A so moving work into forward cannot look like a net win.
   Review unstaged source changes before user signing; a candidate launch must use an approved frozen signed snapshot, not a dirty worktree.
   The local prototype uses `--lm-head-ce-save-stats`; eager and compiled CPU checks passed for loss, logits gradient, and head gradients.
   The user signed `da176f7e69db`, and the [one-MI300A benchmark](chonk-lm-head-ce-stats-benchmark-primus268/experiment.toml) passed as `807222.5`.
   Full-head median time fell from **232.287 to 201.078 ms**, with **12 of 12 pairs** faster, zero measured head-gradient error, and only **96 KiB** more incremental peak allocation.
   The subsequent standalone warm run `807665` measured **2,031.07 tokens/s/GPU** over **11–26** with both decoder replays enabled.
   No CE replay-on control was run, and the screen does not establish a general memory margin.
4. **Time only survivors.**
   Compare each survivor against a fresh matched warm control on the same 16 hosts with exactly one change, 26 finite unskipped updates, and ordinary logs only; retain every sample and report **11–26**.
   Keep diagnostics and timing separate and disallow cold fallback, cache publication, allocator caps, and checkpoint I/O in timing arms.
   A small or inconsistent lead does not advance without a matched repeat.
   Combine winners only after separate success and a new combined headroom and numerical check.

Every outside-sandbox launch needs exact approval; queuing on occupied pinned hosts needs separate permission.

## 1. Width-3584 RMSNorm

**Identity check.** The Primus reference logs TE general RMSNorm for hidden size 3584, BF16 input/weight/output, and FP32 compute.
The signed recipe uses sandwich RMSNorm and selective `layernorm` recompute, with fused residual RMSNorm disabled.
At S4096/MBS2/TP1/CP1 the nominal full-hidden activation has 8,192 rows of width 3,584; verify actual layouts and call sites before benchmarking an isolated replacement.
The head-dim-128 Q/K norm and any KDA-internal norm are distinct paths; neither the hipBLASLt table nor Torch TunableOp tunes these TE normalization kernels.

**First measurement.** Reprocessed the four retained ROCprof CSVs from [job `775686`, update 4](../artifacts/experiment-data/runs/chonk-native-fnuz-eager-rocprof-update4-i910bfcf936d3/20261203T155655Z-f38a8594/output/rocprof/) with [`chonk_rmsnorm_trace.py`](validation/chonk_rmsnorm_trace.py).
Both image 910 and the refreshed image used for `801165` are Primus-based and log the same TE general RMSNorm fallback.
The historical trace used the same S4096/MBS2/GBS4096 geometry and stage layout, but an earlier unpadded source, forced-balanced routing, and profiler instrumentation.
The historical logs identify the width-3584 general fallback; the CSV distinguishes TE’s general family from the tuned family but does not carry runtime tensor dimensions or per-module attribution.
The `8192` and `4096` template traits in the general forward/backward symbols are not runtime hidden sizes.

| Stage / rank | General fwd / bwd / finalize calls | Fwd / bwd / finalize summed seconds | General union | Share of GPU dispatch span |
|---|---:|---:|---:|---:|
| PP0 / 0 | 5,760 / 4,096 / 4,096 | 0.671 / 0.738 / 0.348 | 1.757 s | 0.68% |
| PP1 / 16 | 8,448 / 5,632 / 5,632 | 1.080 / 1.308 / 0.465 | 2.849 s | 1.10% |
| PP2 / 32 | 9,216 / 6,144 / 6,144 | 1.188 / 1.313 / 0.543 | 3.018 s | 1.16% |
| PP3 / 48 | 8,576 / 5,760 / 5,760 | 1.109 / 1.270 / 0.518 | 2.877 s | 1.11% |

The denominator is the approximately 259.30-second span from first GPU dispatch start to last dispatch end on each rank.
The union counts overlapping general norm dispatches once; it is **not** exposed critical-path time, an end-to-end speedup prediction, or a bound on a wider fusion that also changes copies or other kernels.
A hypothetical 2× kernel speedup would save roughly 0.34–0.58% of the historical dispatch span if the observed norm time were fully exposed; the end-to-end gain could be smaller or unmeasurable.
Backward plus its weight-gradient finalizer account for roughly 61–62% of the general-family summed time, so a forward-only microbenchmark would miss most of the observed work.
The excess forward calls are consistent with replay but the unannotated CSV does not assign them to specific sites.

Reproduce the table locally with the standard-library analyzer:

```bash
trace_dir=artifacts/experiment-data/runs/chonk-native-fnuz-eager-rocprof-update4-i910bfcf936d3/20261203T155655Z-f38a8594/output/rocprof
uv run --locked python experiments/validation/chonk_rmsnorm_trace.py "$trace_dir"/rank-{0,16,32,48}/*_kernel_trace.csv
```

### Next decision: include RMSNorm in the stage/EP profile

- Include RMSNorm attribution in the **stage/EP diagnostic**, separate from throughput, using the matched `10/10/12/10` timing stack, stock PP, fixed-seed forced-balanced routing, and its verified read-only warm generation.
  The bounded ROCprof recipe covers one rank each on PP0–PP2 and all 16 PP3 ranks on calls 33–48 in updates 3 and 4, after two updates without active trace capture.
  The signed schedule helpers predict eight forwards and eight backwards per virtual chunk in that window on each stage; report actual coverage and observations by chunk.
- Attribute forward, backward, and dgamma finalize separately; distinguish the width-3584 calls from head-dim-128 and any other norms.
  If symbols alone leave ambiguity, add bounded host-side shape/site markers for attribution only, without GPU fences, tensor copies, or extending lifetimes.
  Report per-call count, GPU duration/union, overlap with non-norm GPU work, and time on the stage dependency chain where it can actually be established.
  Count replay and adjacent packing separately instead of silently attributing them to the norm kernel.
- Retain ordinary finite-update and rank/cache/provenance checks, plus complete traces for the declared windows.
  No checkpointing, publication, fallback, or production setting changes are needed for this diagnostic.
  Freeze the exact launch plan and request explicit approval before any outside-sandbox GPU work.
- If the current sample confirms a small exposed share, park specializing the standalone norm and use the capture for stage/EP attribution.
  If a real opportunity remains, benchmark at the observed shapes and strides against TE, with forward, dinput and dgamma checks, the same epsilon/cast points, and replay compatibility before a full-model timing arm.

**Status:** the historical trace and the 24-SM stage/EP capture keep standalone RMSNorm low priority.
General TE RMSNorm occupied **1.14–1.69%** of the current sampled windows; this is kernel activity, not exposed training time.

## 2. Pipeline stage and virtual-chunk balance

The opportunity is to shorten the recurring work of the stage that limits the pipeline, not to make layer counts equal or reduce the approximately 1.2% ideal fill/drain bubble.
In the [older forced-balanced profiles](EXPERIMENTS.md#balanced-random-router-rocm-profile), `777817` reported a roughly **631 ms** PP3 median combined-call time versus **425–444 ms** on PP0–PP2.
FC2-padded `777860` still showed significant PP3 peer waiting with a reported token max/mean of **1.00**, so not all of that gap is transferable layer compute.
Treat these profiles as evidence for where to look, not a current-stack speedup prediction.

| Already tried | PP0 / PP1 / PP2 / PP3 layer totals | What it established |
|---|---|---|
| Original VPP2 → PP1 memory relief (`770899` → `770931`) | `8/12/12/10` → `9/10/12/11` | Worst sampled fill allocation fell **60.92→53.43 GiB**; the one-update diagnostic did not establish a speedup. |
| PP0 relief; later used by `801165` | `8/11/12/11` | Moved layer 25 from PP0 to PP1; did not change PP2 or PP3 relative to the PP1-relief layout. |
| Forced-balanced VPP2 used by `777817` / `777860` | `10/10/11/11` | Moved earlier boundaries, but PP3's last chunk was still layers **37–42 plus the LM head**. |
| More virtual chunks (VPP4) | `10/10/11/11` | Re-cut the same stage totals; slow or unstable in earlier trials, not a reason to retry VPP4. |

**Specific untested hypothesis:** On the previously profiled forced-balanced VPP2 layout, move the PP2/PP3 boundary in the second virtual chunk from `36|37` to `37|38`.
PP2's second chunk becomes **31–37** instead of **31–36**, and PP3's second chunk becomes **38–42 plus the head** instead of **37–42 plus the head**.
Layer 37 is a KDA/MoE layer; this moves its work, not the head, and leaves layer order, PP/VPP degrees, and the number of PP boundaries unchanged.
The physical totals become `10/10/12/10`; making the same move from the `801165` layout would instead give PP2 **13** layers and is not the first choice.

**Decision gate:** Profile the previously used forced-balanced VPP2 layout on the signed stack before changing it.
Test just this boundary move only if the head-bearing chunk repeatedly delays other stages, layer 37 contributes exposed work rather than mostly waiting, and PP2 has time and memory headroom for a seven-layer chunk.
If PP3 is mainly waiting on UCCL or the head alone sets the pace, optimize that path instead of moving layers.

**Screen complete:** Job `805957` ran the direct forced-balanced screen of `10/10/12/10` with all 26 finite, unskipped updates and averaged **1,873.87 tokens/s/GPU** (**139.894 s/update**) over **11–26**.
The [matched 26-update control](chonk-vpp2-801165-layout-forced-warm26-primus268/experiment.toml), `806022`, held the forced-balanced workload fixed and restored the exact `801165` layout (`8/11/12/11`).
It averaged **1,678.19 tokens/s/GPU** (**156.206 s/update**) over **11–26**, making `10/10/12/10` **11.66% faster in throughput** in this pair.
The pair isolates the **overall layout** difference, not layer 37 alone, because the two layouts also assign different layers to PP0 and PP1.
The [24-SM follow-up](chonk-vpp2-uccl-ep24-warm26-primus268/experiment.toml) uses `10/10/12/10` and leaves both UCCL chunk tuples at default.

## 3. UCCL EP tuning knobs

This inventory is for the normal-throughput EP16 path on four ranks per node, not low-latency inference, HybridEP, or UCCL's separate P2P library.
The image's `source-pins.txt` identifies UCCL [`fdfd78f`](https://github.com/uccl-project/uccl/tree/fdfd78fc3fc94600e11f992a6e189fd589bc4849/ep); the installed `deep_ep/buffer.py` and the signed Megatron dispatcher establish the runtime consumers.

| Knob | Current setting and effect |
|---|---|
| `--moe-deepep-num-sms` | Default **20**, which gives **10 EP channels** and 20 workgroups for the main internode dispatch/combine launches. This is launch sizing, not reserved AMD CUs. Megatron calls `Buffer.set_num_sms`; use positive even counts with the tuple overrides unset for an SM-only comparison. |
| `UCCL_EP_DISPATCH_CONFIG` and `UCCL_EP_COMBINE_CONFIG` | Five integers: `SMs, intra_send_chunk, intra_recv_slots, inter_send_chunk, inter_recv_slots`. The EP16 defaults before normalization are dispatch **`20,36,288,20,128`** and combine **`20,4,288,12,128`**; C++ rounds the last fields to **140** and **132** respectively. The first fields must agree even when only one tuple is overridden. Dispatch config also covers the dispatch leg of backward, and combine config also covers the combine leg of backward. |
| `UCCL_IB_MAX_INFLIGHT_NORMAL` | Default **8 pending commands per GPU-to-host FIFO**. Despite its name, it is read in the shared proxy FIFO loop before the CXI/verbs split. `UCCL_IB_MAX_INFLIGHT_BYTES` adds a byte cap divided among the proxy threads and is unlimited by default; leave it alone initially. |
| GPU threads per workgroup | In the pinned HIP kernels, dispatch uses **768 threads** (`7` send + `1` coordinator + `4` local-peer wavefronts, 64 lanes each); combine uses **1,024** (`16` wavefronts). These are compile-time launch/kernel choices, not knobs in the five-field tuple. |
| CPU proxy threads / queues | **4 proxy workers per rank**, confirmed in CXI startup logs, with **8 GPU-to-host queues per proxy** in the source. Both counts are compile-time and coupled to device indexing and CPU placement; changing them requires a rebuilt extension and separate correctness work. `UCCL_EP_DISABLE_CPU_AFFINITY` changes pinning, not worker count. |

Megatron allocates the maximum of the dispatch and combine buffer-size hints, so channel count and receive slots change scratch as well as launch behavior.
Don't change the SM field in just one tuple; do not copy the older EP8 tuple into this EP16 path.
Check the C++ constraints before proposing chunks, including `intra_recv_slots / 4 > max(intra_send_chunk, inter_send_chunk)` for combine and sufficient inter-node slots after rounding.

`num_qps_per_rank` is accepted by the wrapper constructor but is not used by its implementation on this pin; it is not an EP/CXI tuning knob.
`UCCL_CXI_THREADING` and `UCCL_CXI_NUM_LANES` belong to the separate UCCL P2P endpoint path; EP's own CXI transport requests `FI_THREAD_DOMAIN` directly.
Leave timeout/retry options, AMD atomic/lifetime protections, and the verbs-backed adaptive sleeper out of the performance sweep.

### Staged runtime screen

**0. Build a representative small screen.** Use one EP16 group across four nodes with four MI300As per node, not an EP8 proxy.
Use the Chonk shape (8,192 input tokens per rank, latent width 1,792, top-8 of 256 experts) and one fixed forced-balanced routing fixture across arms.
Exercise all four training communication legs, including cached-layout reuse: native FNUZ forward dispatch, BF16 forward combine and backward traffic, and the FP32 router-probability gradient.
Record the effective tuples and allocated buffer bytes on every rank before testing outputs and teardown.
Time warmed legs and the complete mixed sequence; report worst-rank elapsed time per sample rather than the average of rank times or kernel duration sums.
Bracket candidates with fresh-process baseline repeats on the same hosts and retain the samples; candidates that do not beat baseline variation do not advance.

**1. Screen channel count in isolation.** Compare `--moe-deepep-num-sms` **16 / 20 / 24** with both tuple overrides unset and the proxy settings fixed.
These are 8 / 10 / 12 channels, respectively.
Keep at most two settings, including stock if the lead isn't repeatable: a faster standalone transfer can still slow concurrent GEMMs, so keep the cheaper setting if the timings are tied.

**2. Screen one inter-node chunk axis at a time.** At the chosen SM count `S`, leave the opposite tuple unset and keep the default intra-node fields and **effective** inter-node receive slots.
Two different raw receive values can round to the same effective value; use the effective sizes below explicitly so the candidate changes send granularity, not buffer capacity.

| Side under test | Smaller send chunk | Larger send chunk | Effective receive slots held fixed |
|---|---|---|---:|
| Dispatch | `S,36,288,14,140` | `S,36,288,28,140` | 140 |
| Combine | `S,4,288,6,132` | `S,4,288,22,132` | 132 |

These four probes passed the inspected constructor and EP16 combine launch arithmetic on CPU and the EP16 component fixture on MI300A; this is not full-training qualification.
Apply a fresh-process output/gradient and lifetime check to each before timing, and verify rank agreement, effective buffer sizes, and actual CXI use.
Probe receive slots or intra-node chunks only if the first screen identifies ring pressure or intra-node forwarding as a bottleneck.
Test only the strongest combination once if both directions improve independently; don't cross the full chunk grid with the SM sweep.

**3. Confirm one winner in Chonk.** Run a stock-versus-winner comparison on the same fixed layout, signed stack, forced-balanced routing, and placement.
Use a separate overlap profile if needed to show less exposed EP wait without slowing compute; the full-model timing arm remains unprofiled.
If wins disappear under overlap, stop instead of expanding the search.
Keep FIFO depth at 8 unless evidence points to proxy queueing, and leave compile-time thread counts and other build switches out of this runtime campaign.
The verified [SM-count screen](EXPERIMENTS.md#uccl-ep16-runtime-tuning), Slurm `806002`, selected 24 SMs for the next component screen: **22.105 ms** versus **25.481–25.647 ms** for stock, with **0.165 ms** stock drift.
The [chunk screen](EXPERIMENTS.md#uccl-ep16-runtime-tuning), Slurm `806007`, reproduced the 24-SM default-tuple median within **0.32%** and found no chunk winner, so keep stock tuples.
The matched training screen selected 24 SMs on `10/10/12/10`: job `806167` measured **1,913.94 tokens/s/GPU** versus **1,873.87** in stock 20-SM job `805957` over updates **11–26**.
The **2.14%** throughput gain is a result for this pair, not a default change or a repeatability claim.
