# Distributed training and scaling

For per-rank measurements on one host, see [rank log validation](rank-windows.md).

| Experiment | Keep fixed | Question |
|---|---|---|
| Same-world A/B | Devices, topology, work, microbatches, reduction order | Does the implementation preserve the update and save time? |
| Strong scaling | Total useful work and update definition | How much sooner does the same job finish? |
| Weak scaling | Work configuration per GPU | How much capacity does each added GPU buy? |
| Mixed hardware | Measured rates, memory limits, roles, links | Which assignment reduces waiting? |

Changing the number of ranks can change global batch size, gradient reduction order, and later trajectories. Establish parity within each topology. Report scaling separately.

## Measure the critical path

1. Benchmark each card alone and concurrently using real GEMM shapes, H2D and D2H transfers, peak memory, and collectives at real message sizes. Check PCIe or NVLink, sockets, NUMA, quotas, power, clocks, and temperature. For clusters include inter-node links and data sharding.
2. Synchronize the starting boundary and finish all streams, communication, and the last update. Prefer a coordinator wall clock. If starts and scopes match, use the slowest rank for each window. Do not subtract independent clocks on different hosts.
3. Count games and rows once at their owner. If every rank already reports a global value, read it once. Deduplicate terminal events for migrating games and rows replicated by tensor or pipeline parallelism.
4. Trace rollout, queues, forward, backward, tail, reduction waits, optimizer, and cleanup per rank. Maxima for different stages can belong to different ranks. Follow the dependency chain. If one rank repeatedly waits at a barrier, investigate the last arrival. If every rank waits, inspect the shared producer.

## Preserve the update

With a global weighted mean, let D be the global denominator and Sᵣ the local numerator. When DDP averages gradients over R ranks, use R × Sᵣ / D locally. For a SUM reduction use Sᵣ / D. This assumes every rank participates and D is independent of gradients. Preserve separate masks, advantage statistics, truncation rules, zero-row behavior, and the original handling of D = 0. Verify floating-point order independently.

For accumulated gradients, test flat views, bucketing, delayed synchronization, and overlap only where the original reduction semantics survive. Keep the original communication dtype. Compare before and after reduction, the global norm, clipping, overflow, skipped steps, and update counters. Match collectives even for dynamically unused heads.

Preserve parameter ownership, expert capacity, routes, shard order, microbatch order, optimizer partitioning, and RNG. Check communication streams, buffer lifetimes, and checkpoint recovery. Overlap only after dependencies are satisfied.

## Assign roles

An actor sharing a learner card also consumes inference time. Size the work using measured spare capacity. Preserve environment IDs, team streams, and policy versions when rebalancing. Separate teachers, frozen opponents, or disjoint inference requests where appropriate. Compare against fewer cards if a slow device extends the cycle.

For mixed opponent models, trace calls, batch lengths, queue waits, service time, and version. Group compatible inputs by model, version, shape, and rules. Restore original IDs and invalidate stale caches. Keep the opponent distribution, search budget, and information boundaries unchanged.

Report Rₙ/R₁ throughput scaling and Rₙ/(nR₁) efficiency on comparable devices. For strong scaling include T₁/Tₙ. On heterogeneous hardware use the sum of standalone rates only as a capacity reference. Include rows/game, policy lag, per-card and total throughput, memory, and cost per million useful rows. Shorter games can create apparent superlinear scaling.
