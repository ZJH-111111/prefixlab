import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from prefixlab.__main__ import main
from prefixlab.cache import POLICIES
from prefixlab.experiment import benchmark
from prefixlab.study import compare, run, sweep
from prefixlab.traces import phases, workloads

ROOT = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    def test_paired_seeds_and_complete_grid(self):
        self.assertEqual(phases(101), phases(101))
        self.assertNotEqual(phases(101), phases(102))
        rows = sweep((101, 102))
        self.assertEqual(len(rows), 2 * (3 * 4 * 3 + 2))
        self.assertEqual(len(compare(rows)), 14)
        for item in compare(rows):
            self.assertEqual(item.requests, 2 * 288)
            self.assertEqual(item.wins + item.ties + item.losses, item.seeds)
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                compare(invalid)

    def test_fixed_traces_include_an_adaptive_loss(self):
        rows = benchmark(workloads(), [16], policies=POLICIES)
        eager, gated, adaptive = rows[-3:]
        self.assertEqual(adaptive.workload, "chat")
        self.assertLess(adaptive.reused_tokens, min(eager.reused_tokens, gated.reused_tokens))
        self.assertEqual(adaptive.shadow_keys, 32)
        self.assertEqual(adaptive.history_keys, gated.history_keys)

    def test_budget_matched_replay_and_stored_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            summary = run(dest)
            self.assertEqual(len(summary), 14)
            center = next(
                r for r in summary if (r.block_tokens, r.capacity_tokens, r.window) == (16, 128, 8)
            )
            self.assertEqual(center.adaptive_reused - center.lru_reused, 5088)
            self.assertEqual(center.wins, 12)
            self.assertTrue(any(r.gain_pp < 0 for r in summary))
            ElementTree.parse(dest / "study.svg")
            for name in ("fixed.csv", "seeds.csv", "sensitivity.csv", "study.svg"):
                self.assertEqual(
                    (dest / name).read_text(encoding="utf-8"),
                    (ROOT / "results" / name).read_text(encoding="utf-8"),
                )

    def test_fixed_export_keeps_all_original_rows(self):
        with (ROOT / "results/summary.csv").open(encoding="utf-8") as stream:
            original = list(csv.DictReader(stream))
        with (ROOT / "results/fixed.csv").open(encoding="utf-8") as stream:
            fixed = [
                {k: item[k] for k in original[0]}
                for item in csv.DictReader(stream)
                if item["policy"] != "adaptive"
            ]
        self.assertEqual(len(fixed), 24)
        self.assertEqual(original, fixed)

    def test_cli_rejects_unused_window_and_output_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "summary.csv"
            record = '{"tokens":[1,2]}'
            source.write_text(record, encoding="utf-8")
            for args in (["--window", "3"], ["--trace", str(source), "--out", tmp]):
                with patch("sys.argv", ["prefixlab", *args]), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        main()
                    self.assertEqual(raised.exception.code, 2)
            self.assertEqual(source.read_text(encoding="utf-8"), record)
