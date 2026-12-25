"""Reserve recovery demonstrations by accepted slot, independent of retry count."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
import math
import random

import numpy as np

from preferences import suction_recovery_ratio

TOTAL = 200
MODES = ("partial", "regrip", "retry")
# These scan sizes have clearance for a second approach and side finish.
# Keep the wide, low and legacy cartons on the uninterrupted transport path.
ELIGIBLE = {
    "partial": (1, 3, 4, 5, 7, 8),
    "regrip": (1, 3, 4, 5, 7, 8),
    "retry": (1, 3, 4, 5, 7, 8),
}


def counts(ratio):
    target = TOTAL * suction_recovery_ratio(ratio)
    n = round(target)
    if not math.isclose(n, target, rel_tol=0, abs_tol=1e-10) or (ratio > 0 and not n):
        raise ValueError(f"Choose a recovery ratio divisible by 1/{TOTAL} for an exact quota")
    # Largest remainders preserve the requested total when 4:4:2 is not exact.
    scaled = [n * w for w in (4, 4, 2)]
    result = [x // 10 for x in scaled]
    order = sorted(range(3), key=lambda j: scaled[j] % 10, reverse=True)
    for j in order[: n - sum(result)]:
        result[j] += 1
    return dict(zip(MODES, result, strict=True))


def mixed_order(seed, i):
    return np.random.default_rng([seed, i, 100]).permutation(10)


def protected(seed, i):
    # Keep the standard, alternate-panel and opposite-side placements.
    # Four, five and seven have a dedicated cross-seam slot. Other scans
    # reach the opposite side via the first extra route in collect.mixed.
    cross = 180 + i
    if i not in (2, 4, 5, 6, 7, 9):
        k = next(j for j, route in enumerate(mixed_order(seed, i)) if route < 4)
        cross = (10 + k) * 10 + i
    return {i, 70 + i, cross}


@lru_cache(maxsize=16)
def _plan(seed, ratio, groups):
    eligible = dict(zip(MODES, groups, strict=True))
    for group in groups:
        if len(set(group)) != len(group) or any(type(i) is not int or not 1 <= i <= 9 for i in group):
            raise ValueError("Expected distinct scan indices from 1 through 9")
    rng = random.Random(seed)
    slots = {i: list(range(i, TOTAL + 1, 10)) for i in range(1, 10)}
    for i, bucket in slots.items():
        rng.shuffle(bucket)
        reserved = protected(seed, i)
        slots[i] = [k for k in bucket if k not in reserved]
    remaining = counts(ratio)
    # Every subset of modes must fit in the union of its eligible slots.
    # Checking all seven subsets also protects restricted modes near capacity.
    subsets = [
        (subset, set().union(*(eligible[k] for k in subset)))
        for size in range(1, 4)
        for subset in combinations(MODES, size)
    ]

    def feasible():
        return all(
            sum(remaining[k] for k in subset) <= sum(len(slots[i]) for i in models)
            for subset, models in subsets
        )

    if not feasible():
        raise ValueError(f"Insufficient eligible scan slots for {remaining}")
    assignments = {}
    seen = Counter()
    modes = sorted(MODES, key=lambda k: len(eligible[k]))
    while any(remaining.values()):
        for k in modes:
            if remaining[k] == 0:
                continue
            remaining[k] -= 1
            choices = [i for i in eligible[k] if slots[i]]
            rng.shuffle(choices)
            for i in sorted(choices, key=lambda i: (-len(slots[i]), seen[k, i])):
                slot = slots[i].pop()
                if feasible():
                    assignments[slot] = k
                    seen[k, i] += 1
                    break
                slots[i].append(slot)
            else:
                raise ValueError(f"Could not reserve a {k} slot")
    return assignments


def _groups(eligible):
    if set(eligible) != set(MODES):
        raise ValueError("Missing or unexpected recovery mode")
    return tuple(tuple(eligible[k]) for k in MODES)


def mode(slot, seed, ratio=None):
    """The same slot always retries the same mode, including XY deduplication."""
    if slot not in range(1, TOTAL + 1):
        raise ValueError(f"Invalid tenpack slot {slot}")
    return _plan(seed, suction_recovery_ratio(ratio), _groups(ELIGIBLE)).get(slot)


def settings(seed, ratio=None, *, eligible=None):
    ratio = suction_recovery_ratio(ratio)
    eligible = ELIGIBLE if eligible is None else eligible
    assignments = _plan(seed, ratio, _groups(eligible))
    return dict(
        ratio=ratio,
        counts=counts(ratio),
        eligible={k: list(eligible[k]) for k in MODES},
        slots={str(i): assignments[i] for i in sorted(assignments)},
    )


def saved_plan(batch):
    """Verify against the recorded capabilities, independent of new scene defaults."""
    plan = batch.get("suction_recovery")
    if plan is not None and plan != settings(batch["seed"], plan["ratio"], eligible=plan["eligible"]):
        raise ValueError("Invalid suction recovery plan in settings.json")
    return plan


def audit(root, rows, batch):
    """Keep attempt denominators separate from the final, replayed demonstrations."""
    plan = saved_plan(batch)
    if len(rows) != TOTAL:
        raise ValueError("Incomplete tenpack batch")
    slots = plan["slots"] if plan is not None else {}
    attempts, losses, accepted = Counter(), Counter(), Counter()
    for slot, row in enumerate(rows, 1):
        wanted = slots.get(str(slot))
        event = row["events"].get("suction_recovery")
        actual = event["mode"] if event is not None else None
        if actual != wanted or row.get("slot", slot) != slot or not row["success"]:
            raise ValueError(f"Unmet suction recovery quota at slot {slot}: {actual} vs {wanted}")
        if actual:
            accepted[actual] += 1
        if plan is None or slot % 10 == 0:
            continue
        path = root / "attempts" / f"{slot:02d}.jsonl"
        journal = [json.loads(line) for line in path.read_text().splitlines()]
        for trial in journal:
            if (
                trial["slot"] != slot
                or trial["seed"] != batch["seed"]
                or trial["recovery_mode"] != wanted
                or type(trial["observed_loss"]) is not bool
            ):
                raise ValueError(f"Mismatched recovery selection in {path}")
            key = wanted or "normal"
            attempts[key] += 1
            losses[key] += int(trial["observed_loss"])
        if (
            not journal
            or journal[-1]["failures"]
            or journal[-1]["attempt"] != row["attempt"]
            or (wanted and not journal[-1]["observed_loss"])
        ):
            raise ValueError(f"Missing accepted recovery evidence in {path}")
    target = plan["counts"] if plan is not None else counts(0.0)
    if accepted != Counter(target):
        raise ValueError(f"Recovery quota mismatch: {accepted} vs {target}")
    return dict(
        target=target,
        accepted={k: accepted[k] for k in MODES},
        ratio=sum(accepted.values()) / TOTAL,
        slots=slots,
        scan_attempts=dict(attempts),
        scan_observed_losses=dict(losses),
    )
