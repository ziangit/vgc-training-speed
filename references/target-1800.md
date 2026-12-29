# Evaluating a 1,800 games/s target on one RTX 5090

The original external trainer has not been reproduced here. See the [independent proxy measurements](architecture.md). Batista's [five optimization rounds](https://gist.github.com/pkmnbotguy/4d2175ea1a58554f5e33e4a31c930381) describe about 1,760–1,800 steady games/s and a peak of 1,861 on a 38.2M model. The [training loop notes](https://gist.github.com/pkmnbotguy/c16523eb68390864e1eea49561a4b3d3) document an intermediate configuration. Do not assume every setting remained unchanged.

The [later V10 report, section 10](https://gist.github.com/pkmnbotguy/0fab9f6127cadce3fdd7310567206f04) reports roughly 770–840 games/s with search and endgame work. Use the reference that matches the requested workload.

## Decide what the experiment can establish

- For an existing 13-token trainer, freeze filtering, search, auxiliary losses, resignations, microbatches, and tails. Run A/A and A/B. Use the project's parity requirement.
- For a separately authorized recipe reproduction, list all missing components and deviations. Call a similar locally built architecture a proxy. Evaluate behavior and strength separately.
- For a 21-token trainer, removing eight move tokens changes the model. Keep that change outside an equivalence claim.

## Match the workload

| Component | Reported or intermediate configuration | Verify locally |
|---|---|---|
| Hardware | One RTX 5090, 435 W in an intermediate setup, EPYC 7B13, Rust, PyTorch 2.14.1+cu132 | Actual power and clocks, CPU quota, environment count, other jobs |
| Network | About 38.17M, 12 layers, width 384, 8 heads, FFN 1,024, 13 encoder tokens | QK normalization, bias, gating, residuals, sharing, activation and precision |
| Decisions | 8 move queries, 2 opponent and 3 policy layers, joint actions, preview, value, about 20 heads | Vocabulary, value bins, active heads, labels and loss weights |
| Rollout | 4,096 environments × 32 steps, roughly 12,250–12,400 games | Both seats, turns, endings, resignations, preview, versions, opponents |
| Data | Roughly 164k raw battle decisions, 75.5k retained, 18k preview | Weighting, forced actions, filtering, auxiliary coverage, search rows |
| Update | Single PPO epoch, 2,048 RL plus 256 search rows, accumulation of 8, preview, EMA, hybrid optimizer | Real tails, final divisor, search throughput, lag, resources |

Resignation, row selection, partial auxiliary coverage, and tail dropping can alter gradients and later trajectories even with importance weighting. Keep these settings fixed in an engineering comparison.

## Test sequence

Locate the trainer, assets, data, simulator, league, and search source. Profile the real BF16 path including losses, decoder, optimizer, synchronization, and labels. Test compiled forward and loss regions for many short kernels. Investigate padded shapes, pinned buffers, and simulator grouping only where the timeline supports them.

Check teacher hardware, label age, production and consumption, snapshot versions, and queue depths. A single-card claim must include all inference and background labeling on that card. Do not preload labels to inflate steady-state speed.

At 1,800 games/s, 12,250 games allow 6.806 seconds and 12,400 allow 6.889 seconds. Use actual games per window. Fix the pass criterion before timing. A useful test includes two independent seeds, repeated same-host pairs, and longer continuous windows across representative teams. Check each seed and sustained intervals, and enforce a per-window floor if requested. Report uncertainty if an interval crosses the target.

For matched four-window cycles, use `python3 -B scripts/compare.py windows.jsonl --metric games --target 1800`. Keep seeds separate and verify workload and state independently.
