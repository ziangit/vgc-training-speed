"""Portable VGC time model. Model actual operations per device, not overlapped wall time."""

import argparse
import json
import math
from pathlib import Path


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def estimate(spec):
    if not isinstance(spec, dict) or not all(
        positive(spec.get(k)) for k in ("tflops", "gb_s")
    ):
        raise ValueError("supply calibrated tflops and gb_s")
    blocks = spec.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("supply a nonempty blocks list")
    rows = {}
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("invalid block")
        name = block.get("name")
        if not isinstance(name, str) or not name.strip() or name in rows:
            raise ValueError("bad or repeated name")
        f = block.get("extra_flops", 0)
        b = block.get("bytes", 0)
        if any(type(v) is not int or v < 0 for v in (f, b)):
            raise ValueError("invalid FLOPs or bytes")
        ops = block.get("gemms", [])
        if not isinstance(ops, list):
            raise ValueError("gemms must be a list")
        for op in ops:
            if (
                not isinstance(op, list)
                or len(op) != 4
                or any(type(v) is not int or v <= 0 for v in op)
            ):
                raise ValueError("expected [repeat, M, N, K]")
            f += 2 * math.prod(op)
        if not f and not b:
            raise ValueError("empty block")
        compute = f / (spec["tflops"] * 1e9)
        memory = b / (spec["gb_s"] * 1e6)
        rows[name] = dict(
            flops=f,
            bytes=b,
            compute_ms=compute,
            memory_ms=memory,
            modeled_ms=max(compute, memory),
        )
    compute = sum(v["compute_ms"] for v in rows.values())
    memory = sum(v["memory_ms"] for v in rows.values())
    return dict(
        blocks=rows,
        device_resource_ms=max(compute, memory),
        serial_model_ms=sum(v["modeled_ms"] for v in rows.values()),
        warning="Conditional model. Omitted traffic or operations are zero. Not a measured hardware limit.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    args = p.parse_args()
    try:
        print(
            json.dumps(
                estimate(json.loads(args.spec.read_text())), indent=2, allow_nan=False
            )
        )
    except (ValueError, OSError, OverflowError) as e:
        p.error(str(e))
