# VGC benchmark evidence

These short runs cover different stages of a 33.94M, 21-token policy. See [architecture comparisons](architecture.md) for a separate preview PPO and mixed-league workload. None of these experiments measured playing strength.

## Recalculate three comparisons

This workload used closed-sheet doubles self-play, synchronous PPO, frozen preview, opponent decoding, joint actions, all losses, 1,024-row microbatches with true tails, BF16 rounding, and FP32 accumulation. Each GPU handled 2,048 environments. Each independent window warmed up for three updates and measured eight.

| Records | Change | Games/s, A → B | Gain |
|---|---|---:|---:|
| [Early two-GPU](../assets/early.jsonl), two 575 W RTX 5090s | Short attention, cross-attention, normalization, pinned transfers, native PGO | 1,028.73 → 1,514.59 | 47.23% |
| [Later two-GPU](../assets/dual.jsonl), two 575 W RTX 5090s | A second worker thread per simulator process | 2,211.15 → 2,227.06 | 0.72% |
| [Later single-GPU](../assets/single.jsonl), one 600 W RTX 5090 | Recompute Q/K and overlap one forward with the previous backward | 1,146.66 → 1,156.90 | 0.89% |

Each row has its own control. The single-card run used one GPU on a dual-card host. The tests checked work, actions, RNG, gradient norms, and updated weights. Early simulation checks covered 300 games and 8,332 decisions. Later tests also audited three consecutive updates. The included records let you recalculate rates without distributing the training code, teams, or weights.

```sh
python3 -B scripts/compare.py assets/early.jsonl --metric games
python3 -B scripts/compare.py assets/single.jsonl --metric games --target 1250
```

## What changed decisions

1. Removing data-dependent graph breaks, reusing parameter-free public damage calculations, and prefetching finished trajectories preceded the custom kernels. The early 47.23% gain belongs to the bundle. A holdout pair went from 1,043.25 to 1,542.39 games/s.
2. Worker grouping, less view decoding, and BF16 projection reuse helped before tuning SwiGLU, residual backward, direct V gradients, and short attention. A later synchronized comparison went from 1,805.05 to 1,954.90. Large projections already approached calibrated rates, so smaller operations and waits deserved attention.
3. A longer window yielded 2,273.38 games/s after the length distribution and boundary changed. The original protocol gave 1,945.06. Staggering collection in another matched test improved 1,968.05 to 2,001.53.
4. Opponent decoding, features, and masks together took about 19% less time locally. Training gained 2.18%. A separate trace of over 500,000 rows found no duplicate observations on the same GPU within a wave.
5. A 10.3% standalone simulator gain added only about 0.15% end to end. The second simulator thread gained 0.72% while peak container memory rose from roughly 75 to 133 GiB. One precompute change raised hits from 37/164 to 135/164 with little wall-time benefit.
6. A reused affinity plan placed 96 dual-thread processes on 48 physical cores. Regrouping by available L3 caches and adding action-head and attention changes improved 1,106.06 to 1,145.53. Rollout saved 51.23 of the 57.16 ms per update.
7. Two individually unpromising changes gained 0.65% together over two ABBA cycles and 1.14% over two BAAB cycles. Each arm covered 117,440 games and 2,225,312 rows. Learning fell from 1,125.35 to 1,111.18 ms per update while memory rose from 16,583 to 22,059 MiB. A 20-row tail stall and driver cache write inflated a holdout gain to 12.14%. The reversed repeat gave 0.82%.
8. Screening 70 schedules took about 134 seconds after initialization. Fourteen advanced to gradient checks. Two full runs gained only 0.13% and 0.43%. Extra overlap of 38.54 ms came with 40.29 ms more GPU activity. Neither change was adopted.

## Scaling example

A separate same-host test measured 1,093.39 games/s and 20,718.14 rows/s on one GPU, then 2,198.97 games/s and 41,260.16 rows/s on two. Rows per game changed from 18.95 to 18.76. Row throughput scaled by 1.9915×, about 99.57% efficiency. The apparent 2.011× game scaling reflects game length too. Global work per update changed.

The [UltraFast Bench design](https://ultrafast-bench.github.io/details.html) and [runtime guide](https://github.com/ultrafast-bench/ultrafast-bench/blob/main/starter/runtime/dev/README.md) informed snapshot screening, paired timings, events, and hardware calibration. VGC requires its own training-state checks.
