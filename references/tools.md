# Offline tools

Run these commands from the skill directory with Python 3.9 or newer. The tools read local inputs and print results. Example records contain benchmark statistics only.

```sh
python3 -B scripts/selftest.py
python3 -B scripts/rank_windows.py assets/league-ranks.jsonl --target 2200
python3 -B scripts/topology.py
python3 -B scripts/compare.py assets/single.jsonl --metric games --target 1250
python3 -B scripts/compare.py assets/dual.jsonl --metric rows
```

The tests cover example calculations and malformed records. Optional tensor checks require PyTorch and NumPy. Check finiteness independently because equal NaN bit patterns produce equal digests.

## Host topology

On Linux, [topology.py](../scripts/topology.py) reads allowed CPUs, SMT siblings, and shared L3. Group identifiers describe full cache groups, while the included CPU IDs respect the current affinity mask. Root cgroup fields may miss tighter nested constraints. Check the actual worker masks and quotas before changing placement. The tool does not set affinity.

## State digests

Add the scripts directory to the import path for an isolated diagnostic. Built-in scalars, lists, tuples, and dictionaries with string or integer keys use the standard library. Arrays and dense tensors use their respective packages.

```python
from state_digest import digest

def step_record(model, optimizer, streams, actions):
    return {
        "weights": digest(model.state_dict()),
        "grads": digest({n: p.grad for n, p in model.named_parameters()}),
        "optimizer": digest(optimizer.state_dict()),
        "random": digest(streams),
        "actions": digest(actions),
    }
```

Capture gradients before clearing them and weights and optimizer state after updating. Include device, simulator, and data RNG. Map logical names and shard order explicitly when comparing layouts. [state_digest.py](../scripts/state_digest.py) copies device data to the host, so keep it out of timed runs. It covers shape, dtype, and logical bytes. It cannot verify aliasing, unused buffers, strides, device choice, finiteness, or information visibility. Keep private digests local.

## Two input formats

[rank_windows.py](../scripts/rank_windows.py) takes one row per rank per synchronized step. See [rank fields and checks](rank-windows.md).

[compare.py](../scripts/compare.py) takes one row per **global window** in execution order. Use one UTF-8 JSONL file per contract, seed, workload, and matched trajectory. See the [single-GPU](../assets/single.jsonl) and [two-GPU](../assets/dual.jsonl) examples.

| Fields | Values |
|---|---|
| id, cycle, arm | Unique window string, cycle string, and A or B. Each four rows form ABBA or BAAB. A is the baseline |
| contract, seed, world | Frozen configuration identifier excluding the candidate switch, seed string, and positive integer device count |
| scope, parity, trace | Use end-to-end scope, set parity to true only after independent verification, and supply a common trace identifier for equal inputs and results |
| rows, updates, games | Positive global rows and updates. Optional nonnegative completed games. Omit games for offline work |
| seconds or rank_seconds | One global duration or an array of positive rank times from a common synchronized start. Array length equals world. The slowest rank determines elapsed time |
| learn_ms, peak_mib | Optional mean learner milliseconds per update and peak MiB on the most constrained GPU. Supply consistently |

Default metric is rows/s. The games metric requires positive games. The target uses the selected units. Results include aggregate throughput, per-cycle gains, a descriptive bootstrap interval for median cycle gain when available, and the remaining time gap. The tool checks declared evidence and cannot verify the underlying execution or model state. Never manufacture cycles by repeating a single A/B pair. Follow [measurement](measurement.md) for unmatched data and [distributed training](distributed.md) for scaling.

## Continuous windows and work estimates

Use `python3 -B scripts/pipeline.py steady.jsonl --target 1800` with the [pipeline schema](pipeline.md). For one iteration on one device, pass a JSON file to `python3 -B scripts/roofline.py shapes.json`.

```json
{"tflops":100,"gb_s":900,"blocks":[{"name":"encoder","gemms":[[12,1000,1000,1000]],"bytes":1200000000},{"name":"gather","bytes":40000000}]}
```

Each GEMM is [repeat, M, N, K] and costs 2 × repeat × M × N × K FLOPs. Count backward shapes explicitly. Bytes cover all repetitions. Separate PCIe from device-memory bandwidth. Use decimal TFLOP/s and GB/s. The per-block estimate takes the larger of compute and transfer time. device_resource_ms assumes ideal resource overlap across blocks. serial_model_ms adds sequential block costs. Missing work is omitted. Cache, occupancy, communication, and launch costs can change actual throughput.
