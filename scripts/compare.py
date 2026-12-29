"""Validate matched VGC timing windows. Python 3.9+, no third-party dependencies."""

import argparse
import json
import math
import random
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def read(path):
    rows = []
    seen = set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        msg = f"{path} line {i}"
        require(isinstance(r, dict), msg)
        for field in ("id", "contract", "seed", "cycle", "trace"):
            require(
                isinstance(r.get(field), str) and r[field].strip(),
                f"{msg} missing {field}",
            )
        require(r["id"] not in seen, f"{msg} duplicate window")
        seen.add(r["id"])
        require(r.get("arm") in ("A", "B"), f"{msg} invalid arm")
        require(r.get("parity") is True, f"{msg} missing or failed parity")
        require(r.get("scope") == "end-to-end", f"{msg} scope")
        for field in ("world", "updates", "rows"):
            require(
                type(r.get(field)) is int and r[field] > 0, f"{msg} invalid {field}"
            )
        if "games" in r:
            require(type(r["games"]) is int and r["games"] >= 0, f"{msg} invalid games")
        for k in ("peak_mib", "learn_ms"):
            if k in r:
                require(positive(r[k]), f"{msg} invalid {k}")
        require(
            ("rank_seconds" in r) != ("seconds" in r), f"{msg} supply one time source"
        )
        if "rank_seconds" in r:
            times = r.pop("rank_seconds")
            require(
                isinstance(times, list)
                and len(times) == r["world"]
                and all(map(positive, times)),
                f"{msg} rank times",
            )
            r["seconds"] = max(times)
        require(positive(r["seconds"]), f"{msg} invalid time")
        rows.append(r)
    require(rows and len(rows) % 4 == 0, "need complete four-window cycles")
    for key in ("world", "contract", "seed"):
        require(len({r[key] for r in rows}) == 1, f"mixed {key}")
    for key in ("games", "peak_mib", "learn_ms"):
        require(
            all(key in r for r in rows) or all(key not in r for r in rows),
            f"incomplete {key}",
        )
    require(
        len({(r["trace"], r["rows"], r.get("games"), r["updates"]) for r in rows}) == 1,
        "unmatched trajectory/work; analyze different fixtures separately",
    )
    seen.clear()
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        code = group[0]["cycle"]
        require(
            code not in seen and all(r["cycle"] == code for r in group), "broken cycle"
        )
        seen.add(code)
        require(
            "".join(r["arm"] for r in group) in ("ABBA", "BAAB"), f"{code} wrong order"
        )
    return rows


def pool(rows, arm):
    subset = [r for r in rows if r["arm"] == arm]
    seconds = math.fsum(r["seconds"] for r in subset)
    units = sum(r["rows"] for r in subset)
    updates = sum(r["updates"] for r in subset)
    out = dict(
        windows=len(subset),
        seconds=seconds,
        rows=units,
        updates=updates,
        rows_s=units / seconds,
        ms_update=1000 * seconds / updates,
    )
    if "games" in subset[0]:
        games = sum(r["games"] for r in subset)
        out.update(
            games=games,
            games_s=games / seconds,
            rows_game=units / games if games else None,
        )
    if "peak_mib" in subset[0]:
        out["peak_mib"] = max(r["peak_mib"] for r in subset)
    if "learn_ms" in subset[0]:
        out["learn_ms"] = (
            math.fsum(r["learn_ms"] * r["updates"] for r in subset) / updates
        )
    return out


def estimate(rows, metric="rows", target=None):
    key = metric + "_s"
    a, b = pool(rows, "A"), pool(rows, "B")
    require(a.get(key, 0) > 0 and b.get(key, 0) > 0, "missing/nonpositive primary rate")
    pairs = []
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        x, y = pool(group, "A"), pool(group, "B")
        pairs.append(
            dict(
                cycle=group[0]["cycle"],
                order="".join(r["arm"] for r in group),
                gain_pct=100 * (y[key] / x[key] - 1),
                saved_ms=x["ms_update"] - y["ms_update"],
            )
        )
    gains = [p["gain_pct"] for p in pairs]
    out = dict(
        contract=rows[0]["contract"],
        world=rows[0]["world"],
        metric=metric,
        A=a,
        B=b,
        gain_pct=100 * (b[key] / a[key] - 1),
        saved_ms=a["ms_update"] - b["ms_update"],
        cycles=pairs,
        median_cycle_gain_pct=statistics.median(gains),
        parity_source="declared by caller; trace equality checked, underlying state not inspected",
    )
    if len(gains) >= 2:
        rng = random.Random(407)
        samples = sorted(
            statistics.median(rng.choices(gains, k=len(gains))) for _ in range(10000)
        )
        out["bootstrap95_median_cycle_pct"] = [samples[249], samples[9749]]
    if len(gains) < 5:
        out["warning"] = "Few paired cycles. Interval, if present, is descriptive only."
    if target is not None:
        require(positive(target), "invalid target")
        allowed = 1000 * b[metric] / b["updates"] / target
        out.update(
            target_rate=target,
            allowed_ms=allowed,
            remaining_ms=max(0, b["ms_update"] - allowed),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows")
    p.add_argument("--metric", choices=("rows", "games"), default="rows")
    p.add_argument("--target", type=float)
    args = p.parse_args()
    try:
        print(
            json.dumps(
                estimate(read(args.windows), args.metric, args.target),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (ValueError, OSError, OverflowError) as e:
        p.error(str(e))
