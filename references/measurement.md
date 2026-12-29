# Timing and candidate selection

## Define useful work

Count one game per unique terminal event. Separate normal completions, truncations, resignations, failures, and fallbacks. Track both seats, decisions, preview, training rows, labels, reuse, and repeated epochs separately. Define whether a row represents a joint decision, a slot, or a token. Exclude padding and opponent-only rows from learner counts.

For synchronous PPO, synchronize after warmup and wait for the final update. Include simulation, transfers, preview, inference, decoding, sampling, trajectory assembly, returns and advantages, forward and backward passes, communication, clipping, optimizer, and regular work. For an asynchronous loop, match start and end queue occupancy and reconcile unfinished games and policy versions. See the [pipeline checks](pipeline.md).

Report startup, compilation, profile-guided optimization (PGO), graph capture, warmup, steady state, and drain separately. Include total elapsed time and recurring evaluation, checkpoint, or recovery costs when relevant. Keep instrumented diagnostics separate.

## Budget the opportunity

For work W, time T, and target R, the budget is W/R seconds. Save at least max(0, T − W/R). A serial stage occupying fraction f and accelerated by s gives at most 1/(1 − f + f/s) overall under the serial assumption. For overlapping work, use the dependency graph and union of active intervals.

- Count a matrix product as 2MKN FLOPs. Include forward and both input and weight gradients only where required. Weight dynamic shapes, expert routes, teachers, and head usage by measured frequency.
- Distinguish unique storage capacity, logical reads and writes by dtype, and measured device traffic. Calibrate representative and large GEMMs, copies, pinned transfers, and collectives under the same power settings.
- Use max(FLOPs/sustained compute, bytes/sustained bandwidth) as an optimistic stage estimate. Cache behavior, coalescing, dependencies, shape, and contention affect it.
- Example: 1,835 games in 1,586.13 ms at a target of 1,250 games/s leaves 1,468 ms. Save 118.13 ms, or 3.51 ms per full microbatch if 33.625 such batches carry the entire improvement.
- Divide extra preparation time by net savings per update and round up to estimate break-even updates. Report memory, cost per million valid rows, and long-run risks.

## Decide from paired evidence

Freeze A, B, rollback, the minimum useful improvement, memory ceiling, and stopping budget. Start candidates from the same real data, mutable state, and RNG. Alternate inputs and order during screening. Check library overrides and caches for contamination. Recapture if shapes, pointers, or cache rules change.

Check parity before timing. Include the reference at both ends and record temperatures, clocks, and power. If drift approaches the gain, reverse the order or restart in separate processes. Release dedicated workers after collecting snapshots.

For final comparisons, use the same host, placement, software, seed, and work. Run independent warmed windows in ABBA or BAAB cycles. Warm through representative shapes. Record new tails, compilation stalls, throttling, contention, queue buildup, and failed attempts. Never select only the fastest windows.

Compute each rate as total work divided by total time. Compare full paired cycles, report raw windows, and treat small-sample bootstrap intervals as descriptive. Repeat in reverse order and with a holdout seed when gains are small. Retain the baseline if evidence is inconclusive. Report algorithm changes, estimates, replay timings, and measured end-to-end results separately.
