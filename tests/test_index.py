"""LRU order, end-to-end equivalence and benchmark accounting."""

import io
import itertools
import json
import random
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

from cachetools import LRUCache

from prefixlab.__main__ import main
from prefixlab.bench import CONDITIONS, ORDERS, measure, verify
from prefixlab.cache import POLICIES, PrefixCache, Prompt
from prefixlab.index import KeyLRU
from prefixlab.traces import phases


class IndexTests(unittest.TestCase):
    def test_default_and_opt_in_cover_all_adaptive_indexes(self):
        for kwargs, kind in (({}, LRUCache), ({"index": "keys"}, KeyLRU)):
            cache = PrefixCache(3, 2, "adaptive", history_factor=2, **kwargs)
            indexes = (cache.resident, cache.history, cache.selector.lru, cache.selector.gated)
            self.assertTrue(all(isinstance(index, kind) for index in indexes))
            self.assertEqual([index.maxsize for index in indexes], [3, 6, 3, 3])
        with self.assertRaisesRegex(ValueError, "unsupported index"):
            PrefixCache(3, 2, "lru", index="other")

    def test_key_only_semantics(self):
        index = KeyLRU(2)
        index[b"b"] = True
        index[b"a"] = True
        self.assertFalse(index.get(b"missing"))
        self.assertIn(b"b", index)
        self.assertEqual(list(index), [b"b", b"a"])
        self.assertTrue(index.get(b"b"))
        index[b"c"] = True
        self.assertEqual(list(index), [b"b", b"c"])
        index[b"b"] = True
        self.assertEqual(list(index), [b"c", b"b"])
        with self.assertRaises(ValueError):
            index[b"d"] = False
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                KeyLRU(invalid)

    def test_recency_by_draining_independent_copies(self):
        # cachetools iteration reflects insertion order. Only popitem exposes
        # eviction order; operate on a copy to avoid mutating the measured state.
        rng = random.Random(61)
        prompts = [
            Prompt(tuple(rng.randrange(3) for _ in range(rng.randint(1, 8)))) for _ in range(100)
        ]
        for policy in POLICIES:
            old = PrefixCache(4, 1, policy)
            new = PrefixCache(4, 1, policy, index="keys")
            for prompt in prompts:
                self.assertEqual(old.access(prompt), new.access(prompt))
                indexes = [(old.resident, new.resident)]
                if old.history is not None:
                    indexes.append((old.history, new.history))
                if old.selector is not None:
                    indexes.extend(
                        [
                            (old.selector.lru, new.selector.lru),
                            (old.selector.gated, new.selector.gated),
                        ]
                    )
                for first, second in indexes:
                    copy = deepcopy(first)
                    victims = [copy.popitem()[0] for _ in range(len(copy))]
                    self.assertEqual(victims, list(second))

    def test_cli_preserves_all_policy_results(self):
        outputs = []
        for options in ([], ["--index", "keys"]):
            with patch("sys.argv", ["prefixlab", "--adaptive", "--budgets", "8", *options]):
                with redirect_stdout(io.StringIO()) as output:
                    main()
                outputs.append(output.getvalue())
        self.assertEqual(outputs[0], outputs[1])


class BenchmarkTests(unittest.TestCase):
    def test_balanced_orders_and_adjacent_pairs(self):
        for column in zip(*ORDERS, strict=True):
            self.assertCountEqual(column, range(len(CONDITIONS)))
        pairs = [pair for order in ORDERS for pair in itertools.pairwise(order)]
        self.assertCountEqual(pairs, itertools.permutations(range(len(CONDITIONS)), 2))

    def test_small_paired_replay(self):
        data = phases(101)[:12]
        self.assertEqual(verify({"sample": data}), dict.fromkeys(POLICIES, 12 * len(data)))
        result = measure({101: data}, 4)
        self.assertEqual(result["requests"], len(data))
        self.assertTrue(all(len(times) == 4 for times in result["elapsed_ns"].values()))
        with self.assertRaises(ValueError):
            measure({101: data}, 5)

    def test_reject_equal_aggregate_but_changed_per_seed(self):
        def swapped(streams, condition):
            return 1, [0, 1] if CONDITIONS[condition][1] == "keys" else [1, 0]

        with patch("prefixlab.bench._trial", side_effect=swapped):
            with self.assertRaisesRegex(RuntimeError, "token totals differ"):
                measure({1: [Prompt((1,))], 2: [Prompt((2,))]}, 4)

    def test_archived_medians_and_reuse(self):
        path = Path(__file__).resolve().parents[1] / "results" / "index-bench.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["checks_by_policy"], dict.fromkeys(POLICIES, 91776))
        for group in data["groups"]:
            med = group["median_ms"]
            for condition, times in group["elapsed_ns"].items():
                self.assertEqual(len(times), data["protocol"]["rounds"])
                self.assertEqual(median(times) / 1e6, med[condition])
            for policy, per_seed in group["reused_by_seed"].items():
                self.assertEqual(len(per_seed), len(group["seeds"]))
                self.assertEqual(sum(per_seed), group["reused_tokens"][policy])
                pct = 100 * (1 - med[policy + "_keys"] / med[policy + "_cachetools"])
                self.assertAlmostEqual(pct, group["median_reduction_pct"][policy])
            self.assertAlmostEqual(
                med["adaptive_keys"] - med["lru_keys"], group["adaptive_minus_lru_keys_ms"]
            )
