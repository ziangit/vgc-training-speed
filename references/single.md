# Single-GPU training

Trace simulator send and receive, stragglers, encoding, validation, transfers, preview, battle inference, sampling, readback, GAE, batching, learning, reduction, and optimizer. Log every batch length. Identify which dependency delays the next update.

| Observation | Diagnostic | Next step |
|---|---|---|
| GPU waits for observations, high p95 rollout time | Replay identical actions and verify every wave | Inspect stragglers and IPC |
| Inputs ready but rollout is slow | Separate preview, opponents, features, network, draw, and readback | Look for repeated projections, synchronization, and tiny batches |
| Updates dominate | Alternate graph implementations on real batches, including tails | Weight savings by shape frequency |
| High utilization, low throughput | Check power, clocks, real-shape GEMMs, traffic, and launch gaps | Distinguish contention, small kernels, and waits |
| One unexpectedly slow step | Match shapes, graph captures, driver cache writes, and thermal history | Repeat cold, warm, and reversed runs |

## Simulator and data movement

- Verify native rewrites, PGO builds, and delayed decoding against reference views, requests, actions, and outcomes. Train PGO on preview, switching, forced choices, terminal and long games. Retain the original build. Recheck after rule or encoder changes.
- Inspect CPU affinity, NUMA, shared L3, SMT siblings, memory limits, and quota from inside the container. Compare default placement, GPU-local placement, and balanced cache groups. Verify the actual masks of child workers and trainer threads.
- Keep logical environment, seat, team, and dice streams independent of physical worker layout. Restore result order. Defer expensive decoding only if the original action and RNG order survives.
- Measure bytes and sustained transfer rates. Compare compact protocols, Unix sockets, shared slots, pinned double buffering, or native I/O. Enforce length, sequence, ownership, publish-after-write, and reuse-after-read. Test stale tails, capacity, misframing, and worker failure.
- Gather completed trajectories by index and retain unfinished suffixes. Verify termination flags, discount, pairing, and floating-point order when moving GAE or labels. Prefetch invariant public arithmetic, frozen-model inputs, and finished rows. Keep simultaneous choices isolated.

## GPU execution

Use the [graph playbook](graph-playbook.md) for detailed gates. Compare native SDPA, specialized short attention, and full layout costs. Look for transpose copies, mask expansion, repeated bias reduction, and unplanned precision promotion.

Compile static forward and loss regions if launch gaps dominate. Inspect graph breaks, scalar reads, device constants, and multithreaded compilation. Route unsupported shapes through the reference. Refresh read-only weight layouts after updates. Invalidate logits on version changes. Search deduplication requires identical public input, history, format, version, seat, and support. Preserve visits and budgets.

For flat gradients, batched operations, or fused optimizers, check decay, scaling, clipping, overflow, skipped steps, momentum, and EMA. Prioritize other work if these take only a few milliseconds.

Overlap a subsequent forward with backward only when weights are immutable, accumulation is ordered, and buffers are independent. Fence the final backward before tails, reduction, and clipping. Compare the original, serial split, and concurrent schedules. Preserve the original policy lag for actor/learner overlap. Extra streams, MPS, or processes can increase memory use and contention.
