"""Check steady-state accounting and estimate the remaining wall-time budget."""

import argparse
import math
import json
from collections import Counter
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def analyze(rows, target):
    check(
        rows and type(target) in (int, float) and math.isfinite(target) and target > 0,
        "need windows and a positive target",
    )
    prev = None
    exposed = Counter()
    totals = Counter()
    rates = []
    for r in rows:
        check(isinstance(r, dict), "window must be an object")
        for k in ("contract", "seed", "device"):
            check(isinstance(r.get(k), str) and r[k].strip() and r[k] == rows[0][k], k)
        for k in "step games rows updates actor learner max_lag queue_in queue_out produced consumed labels search_rows".split():
            check(type(r.get(k)) is int and r[k] >= 0, k)
            totals[k] += r[k]
        check(
            ("produced_games" in r) == ("produced_games" in rows[0]),
            "missing production count",
        )
        if "produced_games" in r:
            count = r["produced_games"]
            check(type(count) is int and count >= 0, "invalid production count")
            if not (r["queue_in"] or r["queue_out"]):
                check(count == r["games"], "unbalanced synchronous work")
            if (
                prev
                and r["queue_in"] == 1
                and prev["produced"] == 1
                and prev["consumed"] == 1
                and r["consumed"] == 1
                and prev["queue_in"] == 1
            ):
                check(prev["produced_games"] == r["games"], "FIFO game count mismatch")
            totals["produced_games"] += count
        t = r.get("seconds")
        check(type(t) in (int, float) and math.isfinite(t) and t > 0, "seconds")
        check(r["rows"] and r["updates"] and r["consumed"], "no learning")
        check(
            r["max_lag"] == rows[0]["max_lag"]
            and 0 <= r["learner"] - r["actor"] <= r["max_lag"],
            "policy lag",
        )
        check(
            r["queue_in"] + r["produced"] == r["queue_out"] + r["consumed"],
            "queue balance",
        )
        if prev:
            check(
                r["step"] == prev["step"] + 1 and r["queue_in"] == prev["queue_out"],
                "discontinuity",
            )
            check(
                r["learner"] == prev["learner"] + prev["consumed"]
                and r["actor"] >= prev["actor"],
                "policy sequence",
            )
        e = r.get("exposed_ms", {})
        check(
            isinstance(e, dict)
            and all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0
                for v in e.values()
            )
            and sum(e.values()) <= t * 1000 + 1e-6,
            "exposed time",
        )
        exposed.update(e)
        rates.append(r["games"] / t)
        totals["seconds"] += t
        prev = r
    check(rows[0]["queue_in"] == prev["queue_out"], "queue drained or filled")
    check(not totals["search_rows"] or totals["labels"], "no fresh search labels")
    t = totals["seconds"]
    g = totals["games"]
    check(g, "no games")
    gap = max(0, t - g / target) * 1000
    candidates = []
    for stage, ms in exposed.most_common():
        if ms > 0 and gap > 0:
            candidates.append(
                dict(
                    stage=stage,
                    max_saved_ms_per_window=ms / len(rows),
                    share_of_gap_pct=100 * ms / gap,
                    required_stage_cut_pct=100 * gap / ms if ms >= gap else None,
                )
            )
    return dict(
        contract=prev["contract"],
        seed=prev["seed"],
        device=prev["device"],
        windows=len(rows),
        seconds=t,
        games=g,
        games_s=g / t,
        produced_games=totals.get("produced_games"),
        produced_games_s=totals["produced_games"] / t
        if "produced_games" in totals
        else None,
        slowest=min(rates),
        fastest=max(rates),
        rows_s=totals["rows"] / t,
        rows_game=totals["rows"] / g,
        updates=totals["updates"],
        labels=totals["labels"],
        search_rows=totals["search_rows"],
        target=target,
        allowed_seconds=g / target,
        missing_ms_per_window=gap / len(rows),
        required_time_cut_pct=gap / (10 * t),
        windows_below_target=sum(v < target for v in rates),
        ranked_exclusive_stages=candidates,
        residual_ms_if_all_listed_stages_free=max(0, gap - sum(exposed.values()))
        / len(rows),
        exposed_ms_per_window={k: v / len(rows) for k, v in exposed.most_common()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("windows", type=Path)
    parser.add_argument("--target", type=float, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                analyze(
                    [
                        json.loads(line)
                        for line in args.windows.read_text().splitlines()
                        if line.strip()
                    ],
                    args.target,
                ),
                indent=2,
                allow_nan=False,
            )
        )
    except (ValueError, OSError) as err:
        parser.error(str(err))
