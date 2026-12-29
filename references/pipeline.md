# Training pipelines and time budgets

## Separate engineering changes from recipe changes

Preserve the simulator, policy versions, sampling streams, labels, and updates in an equivalence test. Changing lag, opponents, label generation, minibatches, or resignation needs a separate recipe. Build a serial reference for it, store input and output versions per window, and verify asynchronous execution against that reference. If games get shorter, report turns/game, rows/game, rows/s, and time for a fixed game count.

## Locate the limiting dependency

Budget seconds as unique games divided by target games/s. Count forward, input gradient, and weight gradient products from measured shapes. Track storage traffic, concatenations, and materialized intermediates. Compare isolated timings against concurrent execution on the same host. Include opponents, EMA, teachers, and the learner sharing a card.

- **Idle GPU:** inspect simulation waits, IPC, recompilation, launch overhead, and host synchronization. Try pinned memory, double buffering, or graph capture. Preserve accumulation order, final denominators, tails, and pointer lifetimes.
- **Busy GPU:** measure real-shape matrix products, short attention, normalization, auxiliary heads, optimizer, and memory traffic. Another stream cannot eliminate saturated work.
- **Search bottleneck:** account for production, consumption, discards, reuse, failures, and label age. Move independent GAE, batching, or simulation into gaps. Prove independence before moving work that shares a random stream.
- **Concurrent actor and learner:** use immutable policy snapshots, version handoffs, and completion events. Track stream ownership and lifetime. Finish capture before concurrency. Match queue occupancy at both boundaries and report throughput including fill and drain separately.

## Check continuous windows

Run `python3 -B scripts/pipeline.py windows.jsonl --target 1800`. Supply one contiguous steady-state run per file, excluding warmup.

| Fields | Meaning |
|---|---|
| contract, seed, device | Nonempty strings, constant within a file |
| step, seconds, games, rows, updates | Consecutive step, wall seconds, consumed games, trained battle rows, optimizer updates |
| actor, learner, max_lag | Outer versions at sampling and learning, and maximum permitted lag. Report older decisions in cross-window games separately |
| queue_in, queue_out, produced, consumed | Ready batches at each boundary, then batches made and consumed. Adjacent depths must match and the run must end at its starting depth |
| labels, search_rows | Fresh labels and consumed search rows. Keep search caches separate from the rollout queue |
| produced_games | Optional per-window production count for synchronous or depth-one FIFO execution |
| exposed_ms | Optional map of mutually exclusive critical-path durations in milliseconds. Never include nested or overlapping spans |

For reordered or split batches, verify identities externally. A null required_stage_cut_pct means even eliminating the stage would leave a gap. Missing exclusive timings do not establish a bottleneck.

## Example

The first update consumes the initial 9,200 games and produces 9,450. The second consumes 9,450 and produces 9,600 that remain queued. The measured 18,650 games in 11 seconds yield 1,695.45 games/s. Reaching 1,800 needs about 319.44 ms per window. Removing 90–100 ms of waiting cannot close that gap.

```jsonl
{"contract":"demo","seed":"7","device":"one","step":1,"seconds":5.4,"games":9200,"produced_games":9450,"rows":75000,"updates":5,"actor":0,"learner":1,"max_lag":1,"queue_in":1,"queue_out":1,"produced":1,"consumed":1,"labels":410,"search_rows":9000,"exposed_ms":{"wait":90,"learner":1500}}
{"contract":"demo","seed":"7","device":"one","step":2,"seconds":5.6,"games":9450,"produced_games":9600,"rows":76000,"updates":5,"actor":1,"learner":2,"max_lag":1,"queue_in":1,"queue_out":1,"produced":1,"consumed":1,"labels":430,"search_rows":9300,"exposed_ms":{"wait":100,"learner":1550}}
```

Freeze warmup, window length, seeds, and acceptance rules in advance. Report slow windows, variation, work coverage, and state checks. If the result is close, repeat independent paired cycles and a longer continuous run. Stop when evidence, hardware, or spending limits prevent meaningful progress.
