"""Offline fixtures and parity checks. No training, network or GPU required."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from compare import read, estimate
from state_digest import digest

ROOT = Path(__file__).resolve().parents[1]


class Checks(unittest.TestCase):
    def test_shared_clock(self):
        from rank_windows import load, summarize

        rows = load(ROOT / "assets/league-ranks.jsonl")
        result = summarize(list(reversed(rows)), 2200)
        self.assertEqual(result["games"], 435736)
        self.assertEqual(result["rows"], 3600179)
        self.assertEqual(result["preview"], 697395)
        self.assertEqual(result["windows"], 24)
        self.assertEqual(result["windows_below_target"], 24)
        self.assertAlmostEqual(result["games_s"], 1821.71, places=2)
        self.assertAlmostEqual(result["seconds_to_save_per_update"], 1.71, places=2)
        self.assertAlmostEqual(result["seeds"]["A"]["games_s"], 1758.52, places=2)

    def test_bad_rank_records(self):
        from rank_windows import load, summarize

        rows = load(ROOT / "assets/league-ranks.jsonl")
        for bad in ([], rows[1:], rows + [rows[0]], rows[:2] + rows[4:]):
            with self.assertRaises(ValueError):
                summarize(bad, 2200)
        for delta in (
            dict(rank=2),
            dict(global_games=1),
            dict(global_preview=0),
            dict(global_raw=2),
            dict(stream=rows[1]["stream"]),
            dict(end=float("nan")),
            dict(clock="other"),
            dict(rows=rows[0]["raw"] + 1),
            dict(lag=2),
            dict(begin=rows[0]["end"]),
        ):
            bad = copy.deepcopy(rows)
            bad[0].update(delta)
            with self.assertRaises(ValueError, msg=str(delta)):
                summarize(bad, 2200)
        # Global totals still match, but a producer shifted a game across ranks.
        bad = copy.deepcopy(rows)
        bad[0]["produced_games"] += 1
        bad[1]["produced_games"] -= 1
        with self.assertRaises(ValueError):
            summarize(bad, 2200)

    def test_barrier_wait(self):
        from rank_windows import load, summarize

        rows = load(ROOT / "assets/league-ranks.jsonl")[:4]
        for i, r in enumerate(rows):
            r.update(
                begin=[0.0, 0.1, 4.0, 4.1][i],
                end=[1.0, 2.0, 6.0, 5.0][i],
                lag=0,
                produced_games=r["games"],
            )
        self.assertEqual(summarize(rows, 2200)["seconds"], 6.0)
        rows[2]["begin"] = 1.9
        with self.assertRaises(ValueError):
            summarize(rows, 2200)

    def test_examples(self):
        for name, a, b in [
            ("early", 1028.73, 1514.59),
            ("single", 1146.66, 1156.90),
            ("dual", 2211.15, 2227.06),
        ]:
            out = estimate(read(ROOT / "assets" / (name + ".jsonl")), "games")
            self.assertAlmostEqual(out["A"]["games_s"], a, places=2)
            self.assertAlmostEqual(out["B"]["games_s"], b, places=2)

    def test_rank_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "windows.jsonl"

            def parse(rows):
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )
                return read(path)

            rows = [
                dict(
                    id=str(i),
                    cycle="r",
                    arm=arm,
                    contract="fixture",
                    scope="end-to-end",
                    world=2,
                    seed="s",
                    parity=True,
                    trace="same",
                    updates=4,
                    rows=100,
                    rank_seconds=[1.0, 2.0] if arm == "A" else [1.6, 1.2],
                )
                for i, arm in enumerate("BAAB")
            ]
            tested = parse(rows)
            result = estimate(tested, "rows", 100)
            self.assertAlmostEqual(result["gain_pct"], 25)
            self.assertAlmostEqual(result["remaining_ms"], 150)
            with self.assertRaises(ValueError):
                estimate(tested, "games")
            for delta in (
                dict(rows=101),
                dict(world=1),
                dict(seed="other"),
                dict(parity=False),
                dict(id="1"),
                dict(trace="divergent"),
                dict(arm="A"),
                dict(rank_seconds=[1]),
                dict(rank_seconds=[0, 1]),
                dict(rank_seconds=[1, float("nan")]),
                dict(scope="replay"),
                dict(seconds=2),
            ):
                bad = copy.deepcopy(rows)
                bad[0].update(delta)
                with self.assertRaises(ValueError, msg=str(delta)):
                    parse(bad)
            with self.assertRaises(ValueError):
                parse(rows[:3])

    def test_roofline(self):
        from roofline import estimate

        spec = dict(
            tflops=2,
            gb_s=10,
            blocks=[
                dict(name="up", gemms=[[3, 1000, 1000, 1000]]),
                dict(name="copy", bytes=40000000),
            ],
        )
        result = estimate(spec)
        self.assertEqual(result["serial_model_ms"], 7.0)
        self.assertEqual(result["device_resource_ms"], 4.0)
        with self.assertRaises(ValueError):
            estimate(dict(spec, gb_s=0))
        with self.assertRaises(ValueError):
            estimate(dict(spec, blocks=spec["blocks"] * 2))
        with self.assertRaises(ValueError):
            estimate(dict(spec, blocks=[dict(name="bad", gemms=[[1, 2, 0, 4]])]))

    def test_pipeline(self):
        from pipeline import analyze

        batch = dict(
            seed="s",
            device="g",
            contract="lag1",
            max_lag=1,
            seconds=2,
            rows=90,
            games=10,
            updates=2,
            labels=5,
            search_rows=12,
            produced=1,
            consumed=1,
            queue_in=1,
            queue_out=1,
            exposed_ms={"prep": 30},
        )
        rows = [dict(batch, step=i, actor=i - 1, learner=i) for i in (1, 2)]
        result = analyze(rows, 10)
        self.assertEqual(result["games_s"], 5)
        self.assertEqual(result["required_time_cut_pct"], 50)
        self.assertEqual(result["ranked_exclusive_stages"][0]["share_of_gap_pct"], 3)
        self.assertEqual(result["residual_ms_if_all_listed_stages_free"], 970)
        with self.assertRaises(ValueError):
            analyze([dict(r, produced_games=11) for r in rows], 10)
        self.assertEqual(
            analyze([dict(r, produced_games=10) for r in rows], 10)["produced_games_s"],
            5,
        )
        self.assertEqual(result["missing_ms_per_window"], 1000)
        for diff in [
            dict(actor=0),
            dict(queue_out=0, produced=0),
            dict(seed="t"),
            dict(seconds=float("nan")),
            dict(exposed_ms={"x": 2001}),
            dict(step=8),
            dict(learner=1),
            dict(device="g2"),
            dict(rows=False),
        ]:
            with self.assertRaises(ValueError):
                analyze([rows[0], dict(rows[1], **diff)], 10)
        with self.assertRaises(ValueError):
            analyze([dict(r, labels=0) for r in rows], 10)

    def test_digest(self):
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))
        self.assertNotEqual(digest(0.0), digest(-0.0))
        self.assertNotEqual(digest([1, 2]), digest([2, 1]))
        self.assertNotEqual(digest(None), digest(0))

    def test_dense_cpu(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("optional NumPy/PyTorch not installed")
        x = torch.arange(12, device="cpu", dtype=torch.bfloat16).reshape(3, 4).T
        self.assertEqual(digest(x), digest(x.contiguous()))
        self.assertNotEqual(digest(x), digest(x.flatten()))
        self.assertNotEqual(digest(x), digest(x.float()))
        self.assertNotEqual(digest(torch.tensor(0.0)), digest(torch.tensor(-0.0)))
        self.assertNotEqual(
            digest(np.array([1], dtype=np.int32)),
            digest(np.array([1], dtype=np.uint32)),
        )
        with self.assertRaises(TypeError):
            digest(np.array([None], dtype=object))


if __name__ == "__main__":
    unittest.main()
