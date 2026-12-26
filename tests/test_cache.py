import random
import unittest

from prefixlab.cache import BASELINES, POLICIES, Access, PrefixCache, Prompt
from prefixlab.index import INDEXES


class PrefixCacheTests(unittest.TestCase):
    def test_only_full_blocks_are_reusable(self):
        cache = PrefixCache(8, 2, "lru")
        prompt = Prompt((11, 12, 13))
        self.assertEqual(cache.access(prompt), Access(0, 1, 0))
        self.assertEqual(cache.access(prompt), Access(2, 0, 0))
        self.assertEqual(cache.access(Prompt((11,))), Access(0, 0, 0))

    def test_identical_suffix_does_not_survive_a_prefix_change(self):
        cache = PrefixCache(8, 2, "lru")
        cache.access(Prompt((1, 2, 3, 4, 5, 6)))
        self.assertEqual(cache.access(Prompt((1, 2, 3, 9, 5, 6))).reused, 2)

    def test_namespaces_do_not_share_blocks_or_history(self):
        for policy in POLICIES:
            cache = PrefixCache(4, 1, policy)
            a, b = Prompt((3,), "a"), Prompt((3,), "b")
            cache.access(a)
            cache.access(a)
            self.assertEqual(cache.access(b).reused, 0)
            self.assertEqual(cache.access(b).reused, int(policy != "two-hit"))

    def test_oversized_prompt_retains_shallowest_blocks(self):
        cache = PrefixCache(2, 1, "lru")
        self.assertEqual(cache.access(Prompt((1, 2, 3))), Access(0, 2, 0))
        self.assertEqual(cache.access(Prompt((1, 2, 3))), Access(2, 0, 0))
        self.assertEqual(cache.access(Prompt((1, 4))), Access(1, 1, 1))

    def test_extension_protects_matched_ancestors_during_eviction(self):
        cache = PrefixCache(3, 1, "lru")
        cache.access(Prompt((1,)))
        cache.access(Prompt((4, 5)))
        self.assertEqual(cache.access(Prompt((1, 2, 3))), Access(1, 2, 2))
        self.assertEqual(cache.access(Prompt((1, 2, 3))), Access(3, 0, 0))

    def test_history_cannot_supply_kv_blocks(self):
        cache = PrefixCache(2, 1, "two-hit")
        prompt = Prompt((1, 2))
        self.assertEqual(cache.access(prompt), Access(0, 0, 0))
        self.assertEqual(cache.access(prompt), Access(0, 2, 0))
        self.assertEqual(cache.access(prompt), Access(2, 0, 0))

    def test_history_forgets_by_recency(self):
        cache = PrefixCache(1, 1, "two-hit", history_factor=1)
        for token in [1, 2, 1, 2]:
            self.assertEqual(cache.access(Prompt((token,))), Access(0, 0, 0))
        self.assertEqual(len(cache.history), 1)

    def test_invalid_configuration(self):
        for args in [
            (0, 1, "lru"),
            (1, 0, "lru"),
            (1, 1, "bad"),
            (1, 1, "two-hit", 0),
            (True, 1, "lru"),
            (1, 1.5, "lru"),
            (2, 2, "adaptive", 2, 0),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                PrefixCache(*args)

    def test_differential_against_explicit_prefix_list(self):
        # Independent reference: exact prefixes instead of digests, lists instead
        # of LRU caches. Append untouched old entries after the new priority list.
        rng = random.Random(42)
        prompts = [
            Prompt(tuple(rng.randrange(3) for _ in range(rng.randrange(1, 9)))) for _ in range(250)
        ]
        for policy in BASELINES:
            for capacity in (1, 3, 7):
                caches = [
                    PrefixCache(capacity, 1, policy, history_factor=2, index=index)
                    for index in INDEXES
                ]
                resident, history = [], []
                for prompt in prompts:
                    path = [
                        prompt.tokens[:i] for i in range(1, min(len(prompt.tokens), capacity) + 1)
                    ]
                    hits = sum(p in resident for p in path)
                    keep = []
                    for p in path:
                        if policy == "two-hit" and p not in resident and p not in history:
                            break
                        keep.append(p)
                    after = (keep + [p for p in resident if p not in keep])[:capacity]
                    history = (path + [p for p in history if p not in path])[: 2 * capacity]
                    expected = Access(
                        hits, len(set(after) - set(resident)), len(set(resident) - set(after))
                    )
                    for cache in caches:
                        self.assertEqual(cache.access(prompt), expected)
                        self.assertEqual(len(cache.resident), len(after))
                    resident = after
