"""Allocate decoder weights and physical KV caches under fixed nominal budgets.

Gemma can share one physical KV cache across several decoder layers. Its layers
can also have unequal parameter counts and cache sizes. Each equal-cost group
therefore keeps exactly floor(group_size / 2) units at 8 bits; remaining units
use 4 bits. A singleton remains at 4 bits. Candidate swaps stay inside a group,
so both axes retain their nominal packed payload budget independently.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
import math


_ALLOWED_BITS = {4, 8, 16}


@dataclass(frozen=True)
class GemmaPolicy:
    """W entries index decoder layers; KV entries index physical producer caches."""

    w: tuple[int, ...]
    kv: tuple[int, ...]

    def __post_init__(self):
        for axis in ("w", "kv"):
            try:
                bits = tuple(getattr(self, axis))
            except TypeError as exc:
                raise ValueError(f"{axis} must be a nonempty sequence of bit widths") from exc
            if not bits or any(type(bit) is not int or bit not in _ALLOWED_BITS for bit in bits):
                raise ValueError(f"{axis} must contain bit widths from 4, 8, 16")
            object.__setattr__(self, axis, bits)

    @property
    def key(self) -> str:
        symbols = {4: "4", 8: "8", 16: "f"}
        return "w_" + "".join(symbols[b] for b in self.w) + "__kv_" + "".join(
            symbols[b] for b in self.kv
        )

    def to_json(self) -> dict[str, list[int]]:
        return {"w": list(self.w), "kv": list(self.kv)}

    @classmethod
    def from_json(cls, obj: Mapping[str, Sequence[int]]) -> "GemmaPolicy":
        if not isinstance(obj, Mapping) or set(obj) != {"w", "kv"}:
            raise ValueError("A policy must have exactly the keys w and kv")
        return cls(obj["w"], obj["kv"])


def uniform_policy(n_w: int, n_kv: int, bits: int) -> GemmaPolicy:
    if any(type(n) is not int or n < 1 for n in (n_w, n_kv)):
        raise ValueError("W and KV unit counts must be positive integers")
    return GemmaPolicy((bits,) * n_w, (bits,) * n_kv)


def profile_policy(
    n_w: int, n_kv: int, w_layer: int | None = None, kv_unit: int | None = None,
) -> GemmaPolicy:
    """Upgrade the requested W layer and/or physical cache from the all-4 baseline."""
    base = uniform_policy(n_w, n_kv, 4)
    w, kv = list(base.w), list(base.kv)
    for label, index, axis in (("w_layer", w_layer, w), ("kv_unit", kv_unit, kv)):
        if index is not None:
            if type(index) is not int or index not in range(len(axis)):
                raise ValueError(f"{label} must index an existing unit")
            axis[index] = 8
    return GemmaPolicy(w, kv)


def _costs(values: Sequence[int], label: str) -> tuple[int, ...]:
    result = tuple(values)
    if not result or any(type(value) is not int or value <= 0 for value in result):
        raise ValueError(f"{label} must contain positive integer scalar counts")
    return result


def _groups(costs: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    groups = {}
    for index, cost in enumerate(costs):
        groups.setdefault(cost, []).append(index)
    return tuple(tuple(groups[cost]) for cost in sorted(groups))


def _finite(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Scores and effects must be finite")
    return result


def _axis_budget(bits: tuple[int, ...], costs: tuple[int, ...], axis: str) -> None:
    if len(bits) != len(costs):
        raise ValueError(f"{axis} policy length does not match its cost vector")
    if any(bit not in (4, 8) for bit in bits):
        raise ValueError(f"{axis} allocation budget only permits 4-bit and 8-bit units")
    for group in _groups(costs):
        if sum(bits[i] == 8 for i in group) != len(group) // 2:
            raise ValueError(f"{axis} violates the floor-half quota for cost {costs[group[0]]}")


def validate_budgets(
    policy: GemmaPolicy, w_costs: Sequence[int], kv_costs: Sequence[int],
) -> None:
    """Reject policies that change any equal-cost group's mixed-precision quota."""
    _axis_budget(policy.w, _costs(w_costs, "w_costs"), "w")
    _axis_budget(policy.kv, _costs(kv_costs, "kv_costs"), "kv")


def budget_summary(
    policy: GemmaPolicy, w_costs: Sequence[int], kv_costs: Sequence[int],
) -> dict:
    """Describe nominal payload, including for 16-bit reference conditions.

    These are theoretical packed bits, not measured VRAM. Scales, other tensors,
    allocator overhead, and the actual 16-bit storage used by QDQ are excluded.
    """
    result = {"quota_rule": "floor(group_size / 2) 8-bit units per equal-cost group"}
    for axis, costs in (("w", _costs(w_costs, "w_costs")),
                        ("kv", _costs(kv_costs, "kv_costs"))):
        bits = getattr(policy, axis)
        if len(bits) != len(costs):
            raise ValueError(f"{axis} policy length does not match its cost vector")
        nominal_bits = sum(bit * cost for bit, cost in zip(bits, costs))
        result[axis] = {
            "n_units": len(bits), "scalar_count": sum(costs),
            "n_4bit": bits.count(4), "n_8bit": bits.count(8), "n_16bit": bits.count(16),
            "nominal_bits": nominal_bits, "nominal_bytes": nominal_bits / 8,
            "cost_groups": [
                {"unit_cost": costs[group[0]], "unit_indices": list(group),
                 "high_bit_quota": len(group) // 2,
                 "high_bit_count": sum(bits[i] == 8 for i in group)}
                for group in _groups(costs)
            ],
        }
    return result


def _independent_axis(sensitivity: tuple[float, ...], costs: tuple[int, ...]) -> tuple[int, ...]:
    high = set()
    for group in _groups(costs):
        # Tied later upgrades yield the same lexicographic preference as Qwen.
        high.update(sorted(group, key=lambda i: (sensitivity[i], -i))[:len(group) // 2])
    return tuple(8 if i in high else 4 for i in range(len(sensitivity)))


def _axis_options(bits: tuple[int, ...], sensitivity: tuple[float, ...], costs: tuple[int, ...]):
    def scored(option):
        high = tuple(i for i, bit in enumerate(option) if bit == 8)
        return option, high, math.fsum(sensitivity[i] for i in high)

    yield scored(bits)
    for group in _groups(costs):
        for down in group:
            if bits[down] != 8:
                continue
            for up in group:
                if bits[up] == 4:
                    changed = list(bits)
                    changed[down], changed[up] = 4, 8
                    yield scored(tuple(changed))


def rank_candidates(
    s_w: Sequence[float], s_kv: Sequence[float], interaction: Sequence[float],
    kv_sources: Sequence[int], w_costs: Sequence[int], kv_costs: Sequence[int], count: int = 4,
) -> tuple[GemmaPolicy, list[GemmaPolicy], list[GemmaPolicy]]:
    """Rank up to ``count`` neighbors with at most one cost-preserving swap per axis.

    ``interaction[i]`` is the measured excess change from upgrading W layer i
    together with its physical KV source ``kv_sources[i]``. Multiple W layers
    may share a source; the source sensitivity is counted only once.
    """
    w_costs, kv_costs = _costs(w_costs, "w_costs"), _costs(kv_costs, "kv_costs")
    s_w, s_kv, interaction = (tuple(_finite(value) for value in values)
                              for values in (s_w, s_kv, interaction))
    kv_sources = tuple(kv_sources)
    if len(s_w) != len(w_costs) or len(s_kv) != len(kv_costs) or len(interaction) != len(s_w):
        raise ValueError("Sensitivity, interaction, and cost vector lengths disagree")
    if len(kv_sources) != len(s_w) or any(
        type(source) is not int or source not in range(len(s_kv)) for source in kv_sources
    ) or set(kv_sources) != set(range(len(s_kv))):
        raise ValueError("Every W layer must map to an existing KV unit, and every KV unit must be used")
    if type(count) is not int or count < 1:
        raise ValueError("Candidate count must be a positive integer")
    independent = GemmaPolicy(_independent_axis(s_w, w_costs), _independent_axis(s_kv, kv_costs))
    kv_options = tuple(_axis_options(independent.kv, s_kv, kv_costs))

    def rows():
        for w, w_high, w_score in _axis_options(independent.w, s_w, w_costs):
            for kv, _, kv_score in kv_options:
                if (w, kv) == (independent.w, independent.kv):
                    continue
                additive = math.fsum((w_score, kv_score))
                joint = math.fsum((additive, *(interaction[i] for i in w_high
                                               if kv[kv_sources[i]] == 8)))
                yield w, kv, additive, joint

    # Each pass keeps only count rows; the Cartesian neighborhood is never stored.
    additive = nsmallest(count, rows(), key=lambda row: (row[2], row[0], row[1]))
    joint = nsmallest(count, rows(), key=lambda row: (row[3], row[0], row[1]))
    return (independent, [GemmaPolicy(w, kv) for w, kv, _, _ in additive],
            [GemmaPolicy(w, kv) for w, kv, _, _ in joint])


def best_policy(
    incumbent: GemmaPolicy, candidates: Iterable[GemmaPolicy], means: Mapping[GemmaPolicy, float],
) -> GemmaPolicy:
    """Select validation NLL, then prefer the incumbent, then lexicographic bits."""
    choices = (incumbent, *candidates)
    if any((len(p.w), len(p.kv)) != (len(incumbent.w), len(incumbent.kv)) for p in choices):
        raise ValueError("Candidate and incumbent axes must have matching dimensions")
    return min(choices, key=lambda p: (_finite(means[p]), p != incumbent, p.w, p.kv))
