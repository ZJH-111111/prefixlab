import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from prefixlab.experiment import benchmark
from prefixlab.report import write_results
from prefixlab.traces import read_trace, workloads

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_workloads_show_both_directions(self):
        scan, gated_scan, pairs, gated_pairs, chat, gated_chat = benchmark(workloads(), [8])
        self.assertLess(scan.reuse, gated_scan.reuse)
        self.assertGreater(pairs.reuse, gated_pairs.reuse)
        self.assertEqual(gated_pairs.reused_tokens, 0)
        self.assertEqual(chat.input_tokens, gated_chat.input_tokens)

    def test_trace_replay_counts_the_tail(self):
        prompts = read_trace(ROOT / "examples/branch.jsonl")
        rows = benchmark({"custom": prompts}, [2, 4], 2)
        self.assertEqual([r.reused_tokens for r in rows], [6, 6, 8, 6])
        for row in rows:
            self.assertEqual(row.reused_tokens + row.prefill_tokens, 25)

    def test_malformed_records_include_line_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.jsonl"
            invalid = [
                "[]",
                "{}",
                '{"tokens":[true]}',
                '{"tokens":[1.0]}',
                '{"tokens":[]}',
                '{"tokens":[-1]}',
                '{"tokens":[4294967296]}',
                '{"tokens":[2],"ns":"typo"}',
                '{"tokens":[3],"namespace":""}',
                '{"tokens":[1],"tokens":[2]}',
                '{"tokens":[3],"namespace":"\\ud800"}',
                "oops",
            ]
            for item in invalid:
                path.write_text("\n" + item, encoding="utf-8")
                with self.subTest(item=item), self.assertRaisesRegex(ValueError, r":2:"):
                    read_trace(path)
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty trace"):
                read_trace(path)

    def test_stored_results_are_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_results(benchmark(workloads()), out)
            ElementTree.parse(out / "reuse.svg")
            for name in ("summary.csv", "reuse.svg"):
                self.assertEqual(
                    (out / name).read_text(encoding="utf-8"),
                    (ROOT / "results" / name).read_text(encoding="utf-8"),
                )
