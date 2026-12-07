"""Layer allocation, candidate validation, and paired test statistics."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
import json
import math
import random


from .model_config import QWEN


LAYER_COUNT = QWEN.n_layers
CANDIDATE_COUNT = 4
_ALLOWED_BITS = {4, 8, 16}


@dataclass(frozen=True)
class Policy:
    """One weight bit-width and one KV bit-width for every decoder layer."""

    w: tuple[int, ...]
    kv: tuple[int, ...]

    def __post_init__(self):
        if len(self.w) <= 0 or len(self.w) % 2 or len(self.kv) != len(self.w):
            raise ValueError("w and kv must have the same positive even number of layers")
        for axis in ("w", "kv"):
            bits = tuple(getattr(self, axis))
            if any(
                type(bit) is not int or bit not in _ALLOWED_BITS for bit in bits
            ):
                raise ValueError(f"{axis} must contain bit widths from 4, 8, 16")
            object.__setattr__(self, axis, bits)

    @property
    def key(self) -> str:
        """Compact, unambiguous identifier suitable for checkpoint filenames."""
        symbols = {4: "4", 8: "8", 16: "f"}
        w = "".join(symbols[bit] for bit in self.w)
        kv = "".join(symbols[bit] for bit in self.kv)
        return f"w_{w}__kv_{kv}"

    def to_json(self) -> dict[str, list[int]]:
        return {"w": list(self.w), "kv": list(self.kv)}

    @classmethod
    def from_json(cls, obj: Mapping[str, Sequence[int]]) -> "Policy":
        if not isinstance(obj, Mapping) or set(obj) != {"w", "kv"}:
            raise ValueError("A policy must have exactly the keys w and kv")
        return cls(tuple(obj["w"]), tuple(obj["kv"]))


FP16 = Policy((16,) * LAYER_COUNT, (16,) * LAYER_COUNT)
ALL4 = Policy((4,) * LAYER_COUNT, (4,) * LAYER_COUNT)


def profile_policy(layer: int, condition: str, n_layers: int = LAYER_COUNT) -> Policy:
    """Raise the requested axes to 8 bits on one otherwise all-4-bit layer map."""
    if type(n_layers) is not int or n_layers < 2 or n_layers % 2:
        raise ValueError("n_layers must be a positive even integer")
    if type(layer) is not int or layer not in range(n_layers):
        raise ValueError(f"Layer must be an integer from 0 to {n_layers - 1}")
    if condition not in ("w8", "kv8", "both8"):
        raise ValueError(f"Unsupported profile condition: {condition}")
    all4 = (4,) * n_layers
    high = all4[:layer] + (8,) + all4[layer + 1 :]
    return Policy(
        high if condition in ("w8", "both8") else all4,
        high if condition in ("kv8", "both8") else all4,
    )


def _finite(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite score, got {value!r}")
    return result


def _effect_columns(effects: Mapping[int, Mapping[str, float]]) -> tuple[tuple[float, ...], ...]:
    n_layers = len(effects)
    if n_layers < 2 or n_layers % 2 or set(effects) != set(range(n_layers)):
        raise ValueError("Expected profiles for a contiguous positive even number of layers")
    return tuple(
        tuple(_finite(effects[layer][name]) for layer in range(n_layers))
        for name in ("s_w", "s_kv", "interaction")
    )


def _independent_axis(sensitivity: tuple[float, ...]) -> tuple[int, ...]:
    # On a sensitivity tie, a later 8 yields the lexicographically smaller map.
    n_layers = len(sensitivity)
    high = set(sorted(range(n_layers), key=lambda i: (sensitivity[i], -i))[:n_layers // 2])
    return tuple(8 if layer in high else 4 for layer in range(n_layers))


def _one_swap_axis(bits: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    high = [index for index, bit in enumerate(bits) if bit == 8]
    low = [index for index, bit in enumerate(bits) if bit == 4]
    for from8 in high:
        for to8 in low:
            yield _apply_swap(bits, (from8, to8))


def _apply_swap(bits: tuple[int, ...], swap: tuple[int, int]) -> tuple[int, ...]:
    from8, to8 = swap
    result = list(bits)
    result[from8] = 4
    result[to8] = 8
    return tuple(result)


def _axis_options(bits: tuple[int, ...], sensitivity: tuple[float, ...]):
    for option in (bits, *_one_swap_axis(bits)):
        high = tuple(i for i, bit in enumerate(option) if bit == 8)
        yield option, high, math.fsum(sensitivity[i] for i in high)


def rank_candidates(
    effects: Mapping[int, Mapping[str, float]],
) -> tuple[Policy, list[Policy], list[Policy]]:
    """Return the independent map and two top-four lists from its one-swap neighborhood."""
    s_w, s_kv, interaction = _effect_columns(effects)
    independent = Policy(_independent_axis(s_w), _independent_axis(s_kv))
    kv_options = tuple(_axis_options(independent.kv, s_kv))
    rows = []
    for w, w_high, w_score in _axis_options(independent.w, s_w):
        for kv, _, kv_score in kv_options:
            if (w, kv) == (independent.w, independent.kv):
                continue
            sensitivity_score = math.fsum((w_score, kv_score))
            joint_score = math.fsum(
                (sensitivity_score, *(interaction[i] for i in w_high if kv[i] == 8))
            )
            rows.append((w, kv, sensitivity_score, joint_score))

    sensitivity = nsmallest(CANDIDATE_COUNT, rows, key=lambda row: (row[2], row[0], row[1]))
    joint = nsmallest(CANDIDATE_COUNT, rows, key=lambda row: (row[3], row[0], row[1]))
    return (
        independent,
        [Policy(w, kv) for w, kv, _, _ in sensitivity],
        [Policy(w, kv) for w, kv, _, _ in joint],
    )


def best_policy(
    incumbent: Policy, candidates: Iterable[Policy], means: Mapping[Policy, float]
) -> Policy:
    """Select on validation NLL, preferring the incumbent when its score ties."""
    return min(
        (incumbent, *candidates),
        key=lambda policy: (
            _finite(means[policy]),
            policy != incumbent,
            policy.w,
            policy.kv,
        ),
    )


def _check_incumbent(incumbent: Policy) -> None:
    for name, bits in (("w", incumbent.w), ("kv", incumbent.kv)):
        high_layers = len(bits) // 2
        if bits.count(4) != high_layers or bits.count(8) != high_layers:
            raise ValueError(f"The starting {name} map must have {high_layers} 4-bit and {high_layers} 8-bit layers")


def _unique_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate keys in proposal JSON")
    return obj


def _proposal_axis(bits: tuple[int, ...], swap: object, name: str) -> tuple[int, ...]:
    if swap is None:
        return bits
    if (
        not isinstance(swap, list)
        or len(swap) != 2
        or any(type(index) is not int or index not in range(len(bits)) for index in swap)
    ):
        raise ValueError(f"{name} must be null or [8-bit layer, 4-bit layer] using indices 0 through {len(bits) - 1}")
    from8, to8 = swap
    if bits[from8] != 8 or bits[to8] != 4:
        raise ValueError(f"{name} must move one existing 8-bit layer to 4 bits and vice versa")
    return _apply_swap(bits, (from8, to8))


def parse_llm_candidates(text: str, independent: Policy) -> list[Policy]:
    """Validate four distinct, non-incumbent proposals in the shared candidate space."""
    _check_incumbent(independent)
    source = text.strip()
    lines = source.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json"):
        if lines[-1].strip() == "```":
            source = "\n".join(lines[1:-1])
    try:
        raw = json.loads(source, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as exc:
        raise ValueError("The proposal must be a JSON array of four objects") from exc
    if not isinstance(raw, list) or len(raw) != CANDIDATE_COUNT:
        raise ValueError(f"Expected exactly {CANDIDATE_COUNT} proposals")

    result = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict) or set(item) != {"w_swap", "kv_swap"}:
            raise ValueError(f"Proposal {index} must have exactly w_swap and kv_swap")
        w = _proposal_axis(independent.w, item["w_swap"], f"Proposal {index} w_swap")
        kv = _proposal_axis(independent.kv, item["kv_swap"], f"Proposal {index} kv_swap")
        policy = Policy(w, kv)
        if policy == independent or policy in result:
            raise ValueError(f"Proposal {index} is unchanged or duplicates an earlier proposal")
        result.append(policy)
    return result


def llm_prompt(
    effects: Mapping[int, Mapping[str, float]], independent: Policy,
    model_id: str = "Qwen2.5-1.5B",
) -> str:
    """Create the optional experiment's proposal-only prompt from train summaries."""
    _check_incumbent(independent)
    s_w, s_kv, interaction = _effect_columns(effects)
    w8 = [i for i, bit in enumerate(independent.w) if bit == 8]
    kv8 = [i for i, bit in enumerate(independent.kv) if bit == 8]
    n_layers = len(independent.w)
    high_layers = n_layers // 2
    high_count = {8: "eight", 14: "fourteen"}.get(high_layers, str(high_layers))
    rows = "\n".join(
        f"{i},{s_w[i]:.17g},{s_kv[i]:.17g},{interaction[i]:.17g}" for i in range(n_layers)
    )
    return (
        f"Propose four layer-wise precision allocations to lower next-token NLL for {model_id}.\n"
        "Start each proposal from the same allocation below. For W and KV independently, you may "
        "swap one existing 8-bit layer with one existing 4-bit layer. Change at least one axis, "
        f"with at most one swap per axis. Each axis must retain {high_count} 4-bit and {high_count} 8-bit layers.\n"
        "Return four distinct proposals as a JSON array, without explanation. Each entry must have "
        "w_swap and kv_swap. Each value is [layer to demote from 8 to 4, layer to promote from 4 to 8], "
        f"or null to leave that axis unchanged. Layer indices are 0 through {n_layers - 1}.\n\n"
        f"Starting 8-bit W layers: {w8}\n"
        f"Starting 8-bit KV layers: {kv8}\n\n"
        "The table contains per-layer train-set NLL changes in nats/token. "
        "s_w and s_kv are the changes from upgrading just that axis from an all-4-bit baseline. "
        "interaction is the additional change when both axes are upgraded in the same layer. "
        "Negative values indicate lower NLL.\n"
        "layer,s_w,s_kv,interaction\n"
        f"{rows}\n"
    )


def paired_ci(
    values: Sequence[float], seed: int = 42, resamples: int = 5000
) -> tuple[float, float]:
    """Percentile bootstrap interval from one paired contrast per equal-size document."""
    finite_values = tuple(_finite(value) for value in values)
    if not finite_values or type(resamples) is not int or resamples < 1:
        raise ValueError("A paired interval requires at least one contrast and one resample")
    rng = random.Random(seed)
    count = len(finite_values)
    estimates = sorted(
        math.fsum(rng.choices(finite_values, k=count)) / count for _ in range(resamples)
    )

    def quantile(probability: float) -> float:
        position = probability * (len(estimates) - 1)
        low = math.floor(position)
        high = math.ceil(position)
        weight = position - low
        return (1 - weight) * estimates[low] + weight * estimates[high]

    return quantile(0.025), quantile(0.975)
