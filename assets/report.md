# VGC training performance report

Use a separate record for each model, recipe, topology, and seed. Mark unavailable evidence explicitly.

## Decision

State the primary metric, baseline, candidate, time saved, cost, acceptance threshold, remaining gap, and rollback condition. Identify the evidence as a microbenchmark, short training run, or sustained run.

## Frozen configuration

| Item | Measured or configured value |
|---|---|
| Format, generation, rules, team source, sheet visibility, actions | |
| Simulator revision, model alias, parameters, layers, tokens, heads | |
| Opponent mix, policy lag, filtering, resignation, search and labels | |
| Optimizer, precision, denominators, environments, microbatches, tails | |
| Hardware, topology, CPU affinity and quota, software versions | |
| Contract, seed, warmup, timer boundaries, stop and cost limits | |

## Verification

| Switch | Bottleneck | Maximum savings | First mismatch or parity result | Local timing | Whole-window timing | Cost and decision |
|---|---|---:|---|---:|---:|---|
| A | | | | | | |
| B | | | | | | |

Cover A/A, simulator differences, visibility, legal actions, effective rows, RNG, losses, gradients before and after reduction, clipping, parameters, optimizer, restoration, holdout seeds, and failed candidates. Record combinations and individual removals.

## Measurements

| Cycle and order | Window | Games | Valid rows | Updates | Seconds | Games/s | Rows/s | Rollout ms | Learning ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | | | | | | | | | | |

Record anomalies, cache writes, startup, compilation, warmup, drain, and recurring overhead. Include commands, dependencies, input construction, rollback, and sanitized evidence locations.

## Additional checks

- **Asynchronous execution.** Report queue depths, policy versions, unfinished games, labels produced and consumed, dropped rows, and total time including fill and drain.
- **Architecture comparisons.** Separate public numbers, proxy measurements, and current code. Record turns/game, rows/game, sequence lengths, opponent calls, real and padded rows, GPU time per row, and omitted work.
- **Multiple GPUs.** Record ownership, collective semantics, global denominators, per-rank waits, peak reserved memory, retries, clock source, and state checks. Identify strong or weak scaling.
- **Next experiment.** State the remaining time budget per update and what evidence would change the decision.
