# Adapting a VGC trainer

Keep training data and weights in the owner's environment. A configuration summary, aggregate measurements, and verification results are usually enough for comparison.

## Integration points

Locate observation construction, action mapping, sampling and random streams, row selection, loss numerators and denominators, and update boundaries. Identify whether preview shares the battle network. Record every frozen model, teacher, and search path.

Add read-only counters and switchable implementations alongside the original entry point. Provide a way to restore state, obtain a real batch, execute a step, read state, synchronize, and exit. Retain the original data layout and objectives.

Run A/A, A/B, holdout seeds, and rollback separately for each architecture. Compare gains within a model. Across models, report applicability and failures. For a mixed pool, identify the observation encoder, action vocabulary, sampling probability, RNG, and policy version for each role. See [distributed training](distributed.md) for mixed hardware.

## Candidate matrix

| Workload | Measure | Try | Check |
|---|---|---|---|
| Small MLP, set, or pointer policy | Game duration, IPC bytes, short kernels | Native encoding, stable wire format, prefetch | Ordering, masks, move slots, switch mapping |
| Transformer | Layer shapes, QKV temporaries, attention and tails | Weight layouts, fused normalization, short kernels | Reduction order, rounding, masks, activation lifetime |
| Recurrent or history-based | Lengths, padding, state transfers | Group within sequence boundaries, reuse buffers | Turn order, reset, truncated backpropagation, cross-game leakage |
| Policy, value, opponent and belief heads | Coverage, losses and gradient paths per head | Shared projection, compile combined losses, schedule independent branches | Stop-gradient boundaries, parameter sharing, hidden information |
| Search, expert iteration or distillation | Nodes, positions, labels/s, age, teacher usage | Cache frozen teachers and batch by version | Root budget, noise, stopping, ties, label version |
| Experts or model pools | Routing skew, communication, tail latency | Pack known routes and restore order | Capacity drops, indices, model versions, reductions |
| Offline imitation or replay | Valid tokens, label masks, I/O | Precompute invariants, shard reads, pin buffers | Splits, augmentation, weighting, chronology, future leakage |

At fixed depth and width, projections scale roughly with sequence length and attention products with its square. Moving from 21 to 13 tokens cuts those operation counts by about 38.1% and 61.7%. Cross-attention depends on both query and memory lengths. Moving move tokens from the trunk to a decoder changes information flow and requires separate training and evaluation. Even removing padding can change kernel choice and rounding.

For each model, select a representative workload and a difficult case. Document format, labels, devices, parallelism, parity scope, A/B rates, memory, cost, and decision. Report learner-only evidence in its original units when full games are unavailable.
