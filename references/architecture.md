# Diagnosing differences between architectures

Separate work per game from time per row. Similar parameter counts can hide large differences in sequence lengths, backward paths, and opponent batches.

## Investigation

1. Trace battle, preview, and search leaves separately. Record depth, input tokens, tokens processed by policy layers, decoder queries, opponent count, real rows, and padded rows per call. Identify training-only heads and predictions fed back into the policy. Halving auxiliary supervision may leave forward work unchanged.
2. Count unique games, turns, raw decisions, retained learner rows, preview, search, reselections, and fallbacks per window. Divide learner work by consumed games and inference work by produced games.
3. For a linear projection, count 2 × rows × tokens × input width × output width × layers. Use separate query and memory lengths for cross-attention. Include opponent, anchor, and search models where applicable. State which backward products are needed and any omissions. Use [roofline.py](../scripts/roofline.py).
4. Run a separate serial diagnostic with events on the executing stream. Measure microseconds per game and per executed row. If calls double at the same row count, investigate opponent fragmentation, padding, graph misses, small matrix efficiency, and host synchronization. Keep overlapping stage times separate.
5. Only change the opponent pool in an authorized diagnostic. Keep the model, optimizer, observations, and step definition fixed. Recheck game length and sampling density because the trajectories may change.

## Same-card example

Both workloads used one RTX 5090, real Rust simulations, and team preview training. One was a local proxy based on a published 13-token design. The other was a team's 21-token adaptation with a full league.

| Measure | 13-token proxy | 21-token league |
|---|---:|---:|
| Parameters | 38.18M | 35.87M |
| Trunk and policy | 12 trunk layers, 3 layers over 8 queries | 12 trunk layers, 3 layers over 21 tokens |
| Turns/game | 8.70 | 9.99 |
| Battle PPO rows/game | 8.07 | 8.30 |
| Battle training rows/game including search | 9.08 | 8.30 |
| Major battle projections, GFLOPs/row | 0.756 | 1.196 |
| Estimated major projections, GFLOPs/game | 41.13 | 61.05 |
| Combined games/s across two seeds | 1,866.09 | 949.77 |

The estimates omit other opponent architectures, features, attention products, padding, heads, and optimizers. The proxy used one frozen opponent. Six of its 36 windows fell below 1,800 games/s. The league case measured 12 windows per seed. In a separate single-seed diagnostic using about 30% frozen opponents, the rate changed from 930.66 to 1,108.02 games/s while learner rows/game changed from 8.37 to 9.41. Scheduling alone cannot explain the entire difference.

The 21-token recipe fixed filtering, partial auxiliary loss coverage, EMA coverage, and one-batch lag before testing. The baseline reached 854.28 games/s. Short attention and feed-forward fusion reached 895.75. Public feature, decoder, and preview graph changes reached 938.97. Shared graph memory and preview fusion reached 949.77 and reduced peak reserved memory from 30.39 to 27.26 GiB. These short runs support candidate selection. They do not establish long-term playing strength.

The [two-GPU run](rank-windows.md) reached 1,821.71 games/s on another host with a larger global batch. This cannot establish strict scaling efficiency. The [older 2,227.06 result](evidence.md) used fixed preview and self-play.
