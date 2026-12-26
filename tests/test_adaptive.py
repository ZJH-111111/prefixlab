"""A slow model uses complete prefixes, list ordering and an explicit score sum."""

import itertools
import random
import unittest

from prefixlab.cache import Access, PrefixCache, Prompt
from prefixlab.index import INDEXES


def reference(prompts, capacity, size, window):
    resident, history, eager, gated = [], [], [], []
    scores = []
    use_gate = False

    for prompt in prompts:
        prefixes = [
            (prompt.namespace, prompt.tokens[:n])
            for n in range(size, min(len(prompt.tokens), capacity * size) + 1, size)
        ]

        def step(entries, filter_first, prefixes=prefixes, history=history):
            hits = sum(p in entries for p in prefixes)
            keep = []
            for item in prefixes:
                if filter_first and item not in entries and item not in history:
                    break
                keep.append(item)
            after = (keep + [p for p in entries if p not in keep])[:capacity]
            event = Access(
                hits * size, len(set(after) - set(entries)), len(set(entries) - set(after))
            )
            return after, event

        mode = "two-hit" if use_gate else "lru"
        resident, actual = step(resident, use_gate)
        eager, left = step(eager, False)
        gated, right = step(gated, True)
        history = (prefixes + [p for p in history if p not in prefixes])[: 4 * capacity]
        scores.append(right.reused - left.reused)
        delta = sum(scores[-window:])
        if delta:
            use_gate = delta > 0
        yield mode, actual, len(resident), delta


class AdaptiveTests(unittest.TestCase):
    def test_switch_cannot_import_a_shadow_hit(self):
        cache = PrefixCache(2, 1, "adaptive", window=1)
        for key in [0, 0, 1, 1, 2, 0]:
            self.assertEqual(cache.mode, "lru")
            cache.access(Prompt((key,)))
        self.assertEqual(cache.mode, "two-hit")
        request = Prompt((1,))
        key = request.keys(1, 2)[0]
        self.assertIn(key, cache.selector.gated)
        self.assertNotIn(key, cache.resident)
        self.assertEqual(cache.access(request), Access(0, 1, 1))

    def test_differential_across_bounds_and_namespaces(self):
        rng = random.Random(77)
        prompts = [
            Prompt(tuple(rng.randrange(3) for _ in range(rng.randint(1, 12))), rng.choice("ab"))
            for _ in range(200)
        ]
        for capacity, size, window, index in itertools.product(
            (1, 3, 7), (1, 2), (1, 8, 32), INDEXES
        ):
            cache = PrefixCache(capacity, size, "adaptive", window=window, index=index)
            expected = reference(prompts, capacity, size, window)
            for prompt, (mode, event, count, delta) in zip(prompts, expected, strict=True):
                self.assertEqual(cache.mode, mode)
                self.assertEqual(cache.access(prompt), event)
                self.assertEqual(len(cache.resident), count)
                self.assertEqual(cache.selector.balance, delta)
                self.assertLessEqual(len(cache.selector.deltas), window)
                self.assertLessEqual(len(cache.selector.lru), capacity)
                self.assertLessEqual(len(cache.selector.gated), capacity)
                self.assertLessEqual(len(cache.history), 4 * capacity)
                self.assertLessEqual(count, capacity)
