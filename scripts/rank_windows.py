"""Validate one shared-clock run per seed and merge local counts exactly once."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from pipeline import analyze, check

COUNTS = ("games", "raw", "rows", "preview", "produced_games", "labels", "search_rows")
GLOBAL = ("global_games", "global_raw", "global_preview")


def summarize(records, target):
    runs = defaultdict(lambda: defaultdict(dict))
    config = None
    for r in records:
        check(isinstance(r, dict), "expected an object")
        for k in ("contract", "device", "seed", "clock", "stream"):
            check(isinstance(r.get(k), str) and r[k].strip(), k)
        for k in ("step", "rank", "world", "lag", *COUNTS, *GLOBAL):
            check(type(r.get(k)) is int and r[k] >= 0, k)
        check(r["rank"] < r["world"] and r["lag"] <= 1 and r["step"] > 0, "rank or lag")
        check(r["rows"] <= r["raw"], "kept rows exceed raw rows")
        for k in ("begin", "end"):
            check(type(r.get(k)) in (int, float) and math.isfinite(r[k]), k)
        check(r["end"] > r["begin"], "invalid interval")
        current = tuple(r[k] for k in ("contract", "device", "clock", "world", "lag"))
        if config is None:
            config = current
        check(config == current, "mixed experiment or clocks")
        ranks = runs[r["seed"]][r["step"]]
        check(r["rank"] not in ranks, "duplicate rank in step")
        ranks[r["rank"]] = r
    check(config is not None, "empty input")
    contract, device, clock, world, lag = config
    by_seed = {}
    totals = Counter()
    for seed, steps in runs.items():
        windows = []
        prev = None
        finish = None
        for step, ranks in sorted(steps.items()):
            check(len(ranks) == world, "missing rank")
            check(len({r["stream"] for r in ranks.values()}) == world, "shared stream")
            begin = min(r["begin"] for r in ranks.values())
            end = max(r["end"] for r in ranks.values())
            check(
                max(r["begin"] for r in ranks.values())
                < min(r["end"] for r in ranks.values()),
                "ranks not concurrent",
            )
            if finish is not None:
                check(begin >= finish, "overlapping synchronized steps")
            for rank, r in ranks.items():
                if prev is not None:
                    check(prev[rank]["stream"] == r["stream"], "rank stream changed")
                if not lag:
                    check(r["games"] == r["produced_games"], "synchronous game count")
                elif prev is not None:
                    check(
                        prev[rank]["produced_games"] == r["games"], "rank FIFO mismatch"
                    )
            counts = {k: sum(r[k] for r in ranks.values()) for k in COUNTS}
            for k in GLOBAL:
                check(all(r[k] == counts[k[7:]] for r in ranks.values()), k)
            # Assign the entire gap between steps to the later step.
            windows.append(
                dict(
                    contract=contract,
                    seed=seed,
                    device=device,
                    step=step,
                    actor=step - lag,
                    learner=step,
                    max_lag=lag,
                    updates=1,
                    queue_in=lag,
                    queue_out=lag,
                    consumed=1,
                    produced=1,
                    seconds=end - (begin if finish is None else finish),
                    **counts,
                )
            )
            prev, finish = ranks, end
        metrics = analyze(windows, target)
        for k in ("raw", "preview", "rows"):
            metrics[k] = sum(r[k] for r in windows)
        by_seed[seed] = metrics
        totals.update(
            {
                k: metrics[k]
                for k in (
                    "seconds",
                    "games",
                    "windows",
                    "windows_below_target",
                    "rows",
                    "raw",
                    "preview",
                )
            }
        )
    t = totals["seconds"]
    check(math.isfinite(t), "invalid duration")
    return dict(
        contract=contract,
        device=device,
        world=world,
        clock=clock,
        target=target,
        **totals,
        games_s=totals["games"] / t,
        rows_s=totals["rows"] / t,
        seconds_to_save_per_update=max(0, t - totals["games"] / target)
        / totals["windows"],
        seeds=by_seed,
    )


def load(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("records")
    p.add_argument("--target", type=float, required=True)
    a = p.parse_args()
    try:
        print(
            json.dumps(summarize(load(a.records), a.target), indent=2, allow_nan=False)
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
