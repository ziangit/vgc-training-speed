# From real microbatches to whole-window verification

Use the project's shapes and measured workload. Apply a candidate only when its stage affects end-to-end time.

## Build a reproducible check

- Capture sanitized inputs or the random state necessary to recreate them. Separate battles, preview, and external opponents. Use real batch histograms to select common, tail, and extreme shapes. Preserve dtype, strides, layout, masks, valid rows, and training mode. Check repeatability first.
- When changing the simulator to Rust, compare acting sides, public observations, legal actions, turns, and outcomes using identical teams, random draws, and actions. Include hidden trapping effects, forced slots, conflicting switches, and reselection. Treat default substitutions versus in-place reselection as distinct semantics. Inspect the actual backend even if a JavaScript host calls it.
- Alternate candidates in the same process. Restore the model, gradients, optimizer, EMA, queues, and RNG. Wait for CUDA end events. Compare outputs, input and parameter gradients, then optimizer state. Revert the first failing change.

## Select by symptom

| Evidence | Candidate | Check |
|---|---|---|
| Short attention wastes padded work | Fuse Q/K normalization, attention, and head gating by sequence length | Masks, scale, rounding, and per-head gradient reduction. Validate preview separately |
| Heavy feed-forward traffic | Fuse input projection with SwiGLU and combine gate derivatives | Preserve BF16 boundaries and FP32 weight and bias reduction order |
| Repeated launch overhead | Capture complete battle and preview microbatches separately, retain eager tails | Warm constants and tables before capture. Verify gradient addresses, current weights, denominators, learning rates, and auxiliary scales |
| Reserved memory approaches capacity | Isolate actor, learner, preview, and frozen-model allocations. Share a temporary pool only with verified sequential replay | Keep static inputs independent. Clone live outputs before reuse. Record retries, failures, and peaks |
| Numerous small opponent calls | Group by model identity and snapshot version. Count real and padded rows, calls, and misses | Restore seat order and RNG consumption. Test fusion at fixed batch size before rebucketing |
| Host waits dominate | Reuse pinned buffers, combine transfers, and fence reads and writes with events | Track cross-stream lifetimes and measure the actual wall-time change |

## Rejected candidates

In one 21-token experiment, changing historical opponent buckets from 256 to 64 altered real-row outputs. Serial and asynchronous versions agreed within the new recipe. Restoring the original batch size isolated the numerical difference from fusion.

In another test, splitting large inference batches saved 9.7% across two common shapes in a two-layer microbenchmark. Whole-window throughput fell from 949.77 to 941.59 games/s, with both seeds slower. The unsplit implementation remained preferable.

Remove diagnostic hooks, restart the original entry point, and apply the [timing protocol](measurement.md). Document active switches, uncaptured paths, memory warnings, and rollback.
