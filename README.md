# VGC Training Speed

An **Agent Skill** for profiling Pokémon VGC doubles training and checking whether an optimization speeds up the full training loop.

Use it with your existing simulator or trainer. The skill guides an AI coding agent through finding bottlenecks, designing benchmarks, testing changes behind a switch, and checking that training behavior stays consistent. You can also run the Python tools directly on recorded measurements.

## Keep your training design

The skill asks agents to preserve your engine, model architecture, search and pruning rules, sampling, and early stopping. It includes [checks for pruning and sampling](references/parity.md#pruning-and-sampling) so a candidate cannot qualify as an equivalent speedup just by doing less work. Algorithm changes require your explicit approval and a separate benchmark.

## Try it in a minute

From the repository root, run these offline checks with Python 3.9 or newer.

```sh
python3 -B scripts/selftest.py
python3 -B scripts/rank_windows.py assets/league-ranks.jsonl --target 2200
```

The second command checks 24 synchronized two-GPU updates across two seeds. The learner consumed 435,736 finished games in 239.19 seconds, or **1,821.71 games/s**. Reaching 2,200 would require saving about **1.71 seconds per update**. The [worked example](references/rank-windows.md) explains why adding the two GPU rates can give a misleading answer.

No GPU, network connection, or training data is required for these examples. Tensor-specific tests use NumPy and PyTorch when installed.

## Use with an AI coding agent

Download the [latest release](https://github.com/ziangit/vgc-training-speed/releases/latest) or clone the repository with GitHub CLI.

```sh
gh repo clone ziangit/vgc-training-speed
```

- **If your agent supports Agent Skills**, put the `vgc-training-speed` folder in the skills directory your agent uses. Keep [SKILL.md](SKILL.md) at the folder root and follow your agent’s instructions for loading skills.
- **If your agent reads project files directly**, give it the path to `SKILL.md` and ask it to follow the linked guides. Keep the scripts, references, and examples together so relative paths work.

Skill discovery and invocation vary by agent. Try one of these prompts in your training project.

> Use the vgc-training-speed skill to explain why my 21-token policy trains more slowly than my 13-token policy. Use the existing logs and tell me what evidence is missing.

> Follow vgc-training-speed/SKILL.md to test a faster rollout path. Keep team preview, league sampling, every loss, and the current precision. Verify the update before timing it.

## What's inside

| Task | Start here |
|---|---|
| Understand a slowdown | [Architecture comparison](references/architecture.md) and [measurement protocol](references/measurement.md) |
| Preserve information boundaries and training behavior | [Parity checks](references/parity.md) |
| Test GPU kernels and memory reuse | [Single GPU](references/single.md) and [CUDA graphs](references/graph-playbook.md) |
| Measure a shared learner | [Distributed training](references/distributed.md) and [rank logs](references/rank-windows.md) |
| Reproduce a throughput calculation | [Tool reference](references/tools.md) and [benchmark evidence](references/evidence.md) |
| Document a decision | [Report template](assets/report.md) |

The repository contains guidance, analysis scripts, and sanitized benchmark records. Supply your own trainer, simulator, kernels, model weights, and team pools. Throughput measurements alone cannot establish playing strength.

## License

[MIT](LICENSE) © 2026 ziangit.
