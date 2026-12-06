"""Check physical-cache allocation budgets and the legacy equal-cost limit."""

from itertools import combinations, product
import math
import random
import unittest

from src import allocation as legacy
from src.gemma_allocation import (
    GemmaPolicy, best_policy, budget_summary, profile_policy, rank_candidates,
    uniform_policy, validate_budgets,
)


class GemmaAllocationTest(unittest.TestCase):
    def test_equal_cost_identity_mapping_matches_qwen_candidates(self):
        rng = random.Random(42)
        for tied in (False, True):
            with self.subTest(tied=tied):
                effects = {
                    i: {name: 0.0 if tied else rng.uniform(-0.1, 0.1)
                        for name in ("s_w", "s_kv", "interaction")}
                    for i in range(28)
                }
                expected = legacy.rank_candidates(effects)
                actual = rank_candidates(
                    [effects[i]["s_w"] for i in range(28)],
                    [effects[i]["s_kv"] for i in range(28)],
                    [effects[i]["interaction"] for i in range(28)],
                    list(range(28)), [100] * 28, [50] * 28,
                )
                self.assertEqual(actual[0].to_json(), expected[0].to_json())
                for actual_list, expected_list in zip(actual[1:], expected[1:]):
                    self.assertEqual([p.to_json() for p in actual_list],
                                     [p.to_json() for p in expected_list])

    def test_shared_kv_interaction_matches_exhaustive_small_search(self):
        s_w, s_kv = [-3.0, -2.0, -1.0], [-2.0, -1.0]
        interaction, sources = [0.0, 0.0, -10.0], [0, 1, 0]
        incumbent, additive, joint = rank_candidates(
            s_w, s_kv, interaction, sources, [10] * 3, [20] * 2,
        )
        self.assertEqual(incumbent, GemmaPolicy((8, 4, 4), (8, 4)))
        policies = [
            GemmaPolicy(tuple(8 if i in w else 4 for i in range(3)),
                        tuple(8 if j in kv else 4 for j in range(2)))
            for w, kv in product(combinations(range(3), 1), combinations(range(2), 1))
        ]
        policies.remove(incumbent)

        def score(policy, include_interaction):
            base = math.fsum((math.fsum(s_w[i] for i, bit in enumerate(policy.w) if bit == 8),
                              math.fsum(s_kv[j] for j, bit in enumerate(policy.kv) if bit == 8)))
            correction = [interaction[i] for i, bit in enumerate(policy.w)
                          if include_interaction and bit == 8 and policy.kv[sources[i]] == 8]
            return math.fsum((base, *correction)), policy.w, policy.kv

        self.assertEqual(additive, sorted(policies, key=lambda p: score(p, False))[:4])
        self.assertEqual(joint, sorted(policies, key=lambda p: score(p, True))[:4])
        self.assertEqual(joint[0], GemmaPolicy((4, 4, 8), (8, 4)))

    def test_unequal_cost_swaps_preserve_storage_and_odd_group_quotas(self):
        w_costs, kv_costs = [10, 10, 20, 20, 20, 30], [4, 4, 8]
        independent, additive, joint = rank_candidates(
            [-1, -2, -3, -4, -5, -100], [-1, -2, -100], [1, 2, 3, 4, 5, 6],
            [0, 1, 2, 0, 1, 2], w_costs, kv_costs,
        )
        self.assertEqual(independent.w, (4, 8, 4, 4, 8, 4))
        self.assertEqual(independent.kv, (4, 8, 4))
        for policy in [independent, *additive, *joint]:
            validate_budgets(policy, w_costs, kv_costs)
            summary = budget_summary(policy, w_costs, kv_costs)
            self.assertEqual(summary["w"]["nominal_bits"], 560)
            self.assertEqual(summary["kv"]["nominal_bits"], 80)
            self.assertEqual(summary["w"]["n_8bit"], 2)
            self.assertEqual(summary["kv"]["n_8bit"], 1)
            for axis in ("w", "kv"):
                self.assertLessEqual(sum(a != b for a, b in zip(
                    getattr(policy, axis), getattr(independent, axis))), 2)
        wrong_group = GemmaPolicy((4, 4, 8, 4, 8, 4), independent.kv)
        with self.assertRaises(ValueError):
            validate_budgets(wrong_group, w_costs, kv_costs)

    def test_independent_axes_serialization_and_probes(self):
        policy = GemmaPolicy([4, 8, 16], [8, 4])
        self.assertEqual(policy.w, (4, 8, 16))
        self.assertEqual(policy.key, "w_48f__kv_84")
        self.assertEqual(GemmaPolicy.from_json(policy.to_json()), policy)
        self.assertEqual(uniform_policy(3, 2, 16), GemmaPolicy((16, 16, 16), (16, 16)))
        self.assertEqual(profile_policy(3, 2, w_layer=2, kv_unit=0),
                         GemmaPolicy((4, 4, 8), (8, 4)))
        self.assertEqual(profile_policy(3, 2), uniform_policy(3, 2, 4))
        full_summary = budget_summary(uniform_policy(3, 2, 16), [10] * 3, [20] * 2)
        self.assertEqual(full_summary["w"]["nominal_bits"], 480)
        self.assertEqual(full_summary["w"]["n_16bit"], 3)

    def test_validation_tie_prefers_incumbent(self):
        incumbent = GemmaPolicy((8, 4), (8, 4))
        candidate = GemmaPolicy((4, 8), (4, 8))
        means = {incumbent: 2.0, candidate: 2.0}
        self.assertEqual(best_policy(incumbent, [candidate], means), incumbent)
        means[candidate] = 1.9
        self.assertEqual(best_policy(incumbent, [candidate], means), candidate)
        means[candidate] = math.nan
        with self.assertRaises(ValueError):
            best_policy(incumbent, [candidate], means)

    def test_invalid_shapes_costs_sources_and_measurements_rejected(self):
        for w, kv in [((), (4,)), ((4,), ()), ((True,), (4,)), ((2,), (4,))]:
            with self.subTest(w=w, kv=kv), self.assertRaises(ValueError):
                GemmaPolicy(w, kv)
        with self.assertRaises(ValueError):
            GemmaPolicy.from_json({"w": [4], "kv": [4], "unexpected": 1})
        for kwargs in ({"w_layer": 3}, {"kv_unit": 2}, {"w_layer": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_policy(3, 2, **kwargs)
        valid = dict(s_w=[-1, -2], s_kv=[-1, -2], interaction=[0, 0],
                     kv_sources=[0, 1], w_costs=[1, 1], kv_costs=[1, 1])
        changes = [
            {"s_w": [-1]}, {"s_kv": [math.nan, 0]}, {"interaction": [0]},
            {"kv_sources": [0, 2]}, {"kv_sources": [0, 0]},
            {"kv_sources": [0, True]}, {"w_costs": [1, -1]},
            {"kv_costs": [1, 1.0]}, {"count": 0}, {"count": True},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rank_candidates(**(valid | change))
        with self.assertRaises(ValueError):
            validate_budgets(uniform_policy(2, 2, 16), [1, 1], [1, 1])


if __name__ == "__main__":
    unittest.main()
