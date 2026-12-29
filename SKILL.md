---
name: vgc-training-speed
description: "Profile, optimize, and validate Pokémon VGC doubles training on one or more GPUs. Use for self-play, PPO, imitation learning, search labels, team preview, mixed opponent pools, simulator performance, cross-architecture diagnosis, or throughput regressions in VGC training."
---

# VGC Training Speed

Reduce the wall time needed to train on the intended workload. Follow the project's rules for information visibility, samples, precision, and updates. Keep this skill scoped to VGC doubles training and the components that serve it. Leave strategy, ladder play, and strength tuning to their respective workflows.

## Preserve the developer's training design

Treat the existing engine, architecture, search algorithm, pruning rules, and training recipe as the baseline. Keep thresholds, branch budgets, forced-action shortcuts, early termination, sampling weights, opponent selection, and loss coverage intact. If the trainer already prunes or filters, preserve those decisions. Do not enable, disable, or retune them to meet a speed target.

Before changing execution order, follow the [pruning and sampling checks](references/parity.md#pruning-and-sampling). If a candidate changes algorithmic behavior, pause that candidate. Obtain explicit user authorization for a separate experiment and report its results separately.

## Match the request

- **Report an existing speed.** Check model identity, hardware, logs, and measurement boundaries first. Distinguish measured throughput from a projection.
- **Explain a slowdown.** Separate published results, local proxies, and the actual trainer. Compare work per game and cost per row using the [architecture guide](references/architecture.md). Deliver evidence and a test plan if the user asked for analysis only.
- **Benchmark an implementation.** Preserve the workload. Report complete windows and the gap to the target. Identify independent replicas versus ranks updating one model.
- **Optimize.** Establish the baseline first. Test reversible candidates in order of potential end-to-end savings. Keep a rollback path.

## Establish the experiment

1. Locate the real entry point, simulator or data loader, optimizer, evaluation process, logs, and hardware limits. Check the working tree, active jobs, and existing checkpoints. Isolate changes behind explicit switches.
2. Respect authorized machines, runtime, and spending. For paid tests, verify the upper cost bound, timeout, and teardown. The skill grants no permission to rent, upload, publish, restart other jobs, or play publicly. If hardware is unavailable, label offline estimates clearly.
3. Record format, generation, rules, closed or open team sheets, observations, action heads, model shape, token count, team source, opponent distribution, search, precision, minibatches, and global work in the [report template](assets/report.md). Repeat the baseline on new hardware. Give each model its own A/B test.
4. Choose a primary metric and acceptance threshold before testing. Examples include valid learner rows/s, elapsed time for fixed work, cost per million valid rows, and peak memory. Default to byte equality on deterministic paths. Report any missing proof.

## Choose a procedure

- Start with [VGC parity](references/parity.md) and the [pipeline and stopping rules](references/pipeline.md).
- For different model families, teachers, leagues, or replay data, use the [adapter checklist](references/adapters.md).
- For profiling, read [timing and selection](references/measurement.md), [single-GPU execution](references/single.md), and [fusion and graph capture](references/graph-playbook.md).
- For multiple GPUs, read [distributed training](references/distributed.md). For synchronous ranks sharing one clock, use [rank accounting](references/rank-windows.md).
- For measured examples, see [benchmark evidence](references/evidence.md). For the published 38.2M, 13-token case, use the [1,800 games/s protocol](references/target-1800.md).
- Use the [offline tools](references/tools.md) to check work estimates, continuous windows, and paired timings. The scripts cannot establish model parity by themselves.

## Test and iterate

1. **Repeat A against itself.** Start from identical state. Compare actions, samples, and updates. Investigate RNG ownership, reduction order, precision, and races before claiming parity. Count unique games, decision rows, learner rows, preview rows, labels, and updates separately. For offline data use samples or tokens per second.
2. **Quantify the gap.** Convert the target to milliseconds per update. Trace the dependencies delaying the next completion. Use actual matrix shapes and transfer volumes. Discard hypotheses whose maximum possible savings cannot explain the gap on their own. Avoid adding overlapping intervals.
3. **Screen on real inputs.** Check indexing, masks, memory lifetimes, and synchronization. Test forward values, saved activations, and backward results on typical shapes and real tails, including forced switches, empty slots, preview, and terminal states. Alternate implementations in one process, resetting all mutable state. Use snapshots only for ranking.
4. **Verify complete updates.** Compare each loss, accumulated gradients, clipping, optimizer state, weights, and random streams. Test consecutive steps, another seed, and checkpoint restoration where relevant. Investigate any missing samples, numerical drift, or memory failure before proceeding.
5. **Measure whole windows.** Profile individual stages separately. Restart without instrumentation for final timings. Use symmetric paired runs on the same host. Compare the baseline, combined changes, and removal of individual changes. Record memory and interactions.
6. **Decide.** Compare the gain with run-to-run variation and added resource cost. If the target is missed, rerank candidates using the latest timing evidence. Stop when the budget, available data, hardware, or parity requirements rule out further useful tests. Record why. Keep the original when the improvement is inconclusive.

Changing policy lag, filtering, losses, RNG streams, or the training algorithm requires a separately authorized experiment. Establish a serial reference for that recipe. Never attribute a difference between recipes to an equivalent implementation change.

## Deliver

Report baseline and candidate rates, absolute time saved, sample composition, effective rows, memory, cost, uncertainty, verification scope, and rollback commands. Separate screening, end-to-end measurements, and estimates. Use only approved aggregate data in shared material. Keep team lists, private opponent identities, unreleased weights, raw conversations, credentials, and host identifiers local.
