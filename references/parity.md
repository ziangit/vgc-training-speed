# VGC parity checks

Define what may change before optimizing. Treat a simulator defect or an information leak as a separate correctness fix. Its before-and-after timings cannot establish a behavior-preserving speedup.

| Boundary | Preserve | Stress cases |
|---|---|---|
| Battle | Generation, rules, simulator revision, teams, seats, ties, disconnects, fallback | Double knockouts, expiring weather, priority, speed ties, revival, chained switches |
| Observation | Public log, acting player's request, allowed sheets, masks, memory and resets | Unrevealed moves, items or reserves in closed team sheets (CTS). Open team sheets (OTS) still hide pending choices and RNG |
| Actions | Preview order, leads, reserves, targets, conditional or joint support, empty slots | Both slots switching to one reserve, repeated use of a limited mechanic, changed second-slot support |
| Sampling | Game IDs, environments, seat, team and battle RNG, exploration, legal ordering, policy version | Arrival-order reordering, skipped random draws on forced choices, padding affecting reductions |
| Trajectory | Reward, truncation, retained indices, behavior log probabilities, value, versions, labels and weights | Splitting terminal GAE, missing or duplicated partial games, teacher changes |
| Learning | Real minibatch order, loss components and divisors, casts, accumulation, reduction, clipping, optimizer | Unequal per-rank weights, padded batch statistics, illegal actions in entropy |

Simulators may need hidden state. Isolate any existing privileged critic or supervision path from the policy, team preview, search allocation, and inference cache. For a counterfactual test, hold public history and the acting player's request fixed and vary private opponent fields. Policy inputs and corresponding outputs should stay unchanged.

## Pruning and sampling

Record where the reference prunes search branches, filters training rows, skips forced actions, or ends games early. Preserve the exact comparisons, tie-breaking, traversal order, random draws, and stopping budgets. A faster search can expand more nodes under the same time limit. Report that difference even if the final move agrees.

- Replay positions just below, at, and just above each threshold. Include tied scores, forced switches, and a position where a branch cut changes the remaining search budget.
- Compare retained branch IDs, visit counts, cutoff reasons, search labels, and the RNG state after each decision. Check which training rows survive, their weights, and the loss denominator.
- If a wall-clock cutoff prevents deterministic replay, use a fixed recorded trace for kernel diagnosis. Measure the original time-limited search separately and disclose any unresolved parity gap. Do not silently replace the production budget.

## Verification sequence

1. **Repeat the baseline.** Pin code, build, driver, weights, optimizer, data, pool, seeds, and topology. Document any determinism settings used only in audits.
2. **Run simulator differentials.** Feed identical initial states, random draws, and actions to the project's trusted Showdown implementation and the candidate. Compare battle logs, requests, pending seats, terminal state, RNG, and then encoding. Normalize only irrelevant metadata. Retain raw mismatches locally. Count games, decisions, and fallbacks, including those that produce the same winner.
3. **Replay real batches.** Check logits, legal support, conditional probabilities, values, auxiliary heads, losses, and saved intermediates. Exercise original BF16, FP16, or FP32 boundaries, multiple input scales, noncontiguous layouts, empty slots, tail sizes, and extreme masks. Legal probabilities, losses, and gradients must be finite. Preserve permitted negative infinity at masked positions. Vary scratch-buffer initial values to expose stale reads and partial writes.
4. **Audit full updates.** Compare accumulated gradients before and after communication, clipping, weights, Adam moments, Muon state, EMA, counters, schedules, AMP scaling, skipped steps, and RNG. Include a real tail and subsequent updates. Three consecutive updates are a useful starting point. Verify a save, restore, and next update after storage or sharding changes.
5. **Exercise the full system.** Compare sanitized observations, pending seats, actions, outcomes, and RNG at every rollout wave. Check counts and state after updates. Repeat with other seeds, teams, and shapes.

For byte equality, matching actions, a similar win rate, or high gradient cosine similarity cannot establish parity. Bisect the first mismatch by wave, microbatch, layer, tensor, and element. Save a minimal local reproduction and revert the affected shape or switch. Report any explicitly authorized numerical tolerance separately, with thresholds, finiteness checks, and quality gates fixed in advance.
