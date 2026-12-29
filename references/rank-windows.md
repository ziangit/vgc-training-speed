# Checking synchronized rank logs

Use this format for one host, one monotonic clock, and one synchronized learner update per step. Each rank must own distinct completed games. When several ranks train on the same trajectories, assign each terminal event to one owner first. The script does not model unsynchronized hosts, asynchronous parameter servers, queues deeper than one batch, or separate producer-only and learner-only ranks.

## Verify training first

- Start from common weights and distinct environment, team, and action streams. Keep opponents fixed through each game. Specify which league and history updates are local or global. Compare each rank against its own reference trajectory.
- When the recipe uses global advantage normalization, combine statistics separately for battle and preview before filtering. Follow the original denominators. Preserve real tails. See [gradient scaling](distributed.md) for the difference between SUM and DDP averaging.
- Include a parameter used on only one rank. Keep globally unused gradients absent when required. Copy back into existing gradient buffers if CUDA graphs depend on their addresses. Separate process groups or enforce consistent ordering when actor and learner threads issue collectives.
- Check learning rates, EMA, auxiliary normalization, and snapshot schedules against global game counts. In audit windows compare synchronized weights, optimizer state, clipped gradients, and EMA across ranks. Check again after draining.

## Run offline

```sh
python3 -B scripts/rank_windows.py assets/league-ranks.jsonl --target 2200
```

The [example](../assets/league-ranks.jsonl) uses anonymized seeds and a shifted clock origin. Export one line per rank per steady-state update. Check fill and drain separately before exporting. Each seed represents one independent run with the same configuration and devices.

| Fields | Meaning |
|---|---|
| contract, device, clock | Configuration, topology, and common clock identifiers. Use the same time origin for all ranks in a run |
| seed, stream | String seed label and stable, unique shard label for each rank |
| world, rank, step | Number of processes, zero-based rank, contiguous positive update number |
| begin, end | Seconds after synchronized start and through all local completion. Steps cannot overlap |
| lag | Fixed 0 for synchronous consumption or 1 for consuming the previous batch and producing the next |
| games, produced_games | Local unique games consumed and produced. Exclude search branches, duplicate seats, and unconsumed games from consumption |
| raw, rows, preview | Local pre-filter battle rows, actual trained battle rows, and actual preview training rows. This format requires rows ≤ raw |
| global_games, global_raw, global_preview | Independently measured global totals at synchronization, repeated on each rank |
| labels, search_rows | Newly produced search labels and consumed search training rows. Use zero when disabled |

The tool rejects missing or duplicate ranks, mixed clocks, per-rank queue mismatches, and inconsistent global totals. It counts the interval from the earliest first start through the latest last finish, including gaps between steps. Updates count once. Rates across seeds use total consumed games divided by total elapsed seconds.

Inspect each seed's slowest window and target misses. Labels alone cannot prove clock origin, uniqueness, correct boundary batches, or model parity.

## Worked result

The Rust simulation case retained a mixed league, preview PPO, and real tail batches. Each seed had 12 updates. The rates were 1,758.52 and 1,888.30 games/s. Together they covered 435,736 games, 3,600,179 trained battle rows, and 697,395 preview rows in 239.19 seconds. All 24 windows fell below 2,200 games/s. The combined **1,821.71 games/s** leaves a gap of about 1.71 seconds per update.
