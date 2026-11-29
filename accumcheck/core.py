"""Exact audits of declared loss-reduction arithmetic. No training code executes."""
from fractions import Fraction
import json
import re

MAX_BYTES = 8 * 1024 * 1024
MAX_BATCHES = 50000


class InputError(ValueError):
    """The ledger is not a complete, supported arithmetic description."""


def _keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise InputError("expected an object")
    if set(obj) - set(required) - set(optional) or set(required) - set(obj):
        raise InputError("unknown or missing fields: expected " + ", ".join(required))


def _int(value, name, low=0, high=10**12):
    if type(value) is not int or not low <= value <= high:
        raise InputError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _ratio(value, name):
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or len(value) > 64:
        raise InputError(name + " must be an integer or a short exact rational string")
    if not re.fullmatch(r"[+-]?\d+(?:/\d+|\.\d+)?", value):
        raise InputError(name + " must use integer, decimal or numerator/denominator syntax")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise InputError(name + " is not a finite rational") from exc
    if result.denominator > 10**18:
        raise InputError(name + " denominator must be at most 10^18")
    if result < 0 or result > 10**12:
        raise InputError(name + " must be nonnegative and at most 10^12")
    return result


def _name(value, field):
    if not isinstance(value, str) or not value or len(value) > 128:
        raise InputError(field + " must be a nonempty string of at most 128 characters")
    return value


def _fmt(value):
    return str(value)


def load_ledger(text):
    """Parse JSON without accepting duplicate keys, nonfinite values or floats."""
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise InputError("ledger exceeds 8 MiB")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise InputError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def bad_float(value):
        raise InputError("use quoted exact rational strings instead of JSON floats: " + value)

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_float=bad_float,
                          parse_constant=bad_float)
    except (ValueError, RecursionError) as exc:
        raise InputError(str(exc)) from exc


def audit(ledger):
    """Audit a complete rank-by-microstep grid for each optimizer update.

    A mean-reduced batch has one coefficient per valid target equal to
    backward_scale / targets / sync_divisor. A sum-reduced batch omits
    the targets divisor. Compare each with 1 / total_targets.
    """
    _keys(ledger, ("version", "world_size", "sync_divisor", "windows"))
    if type(ledger["version"]) is not int or ledger["version"] != 1:
        raise InputError("version must be 1")
    world = _int(ledger["world_size"], "world_size", 1, 1024)
    divisor = _ratio(ledger["sync_divisor"], "sync_divisor")
    if divisor == 0:
        raise InputError("sync_divisor must be positive")
    windows = ledger["windows"]
    if not isinstance(windows, list) or not 1 <= len(windows) <= 10000:
        raise InputError("windows must be a nonempty list with at most 10000 entries")
    names = set()
    results = []
    batch_count = 0
    for window in windows:
        _keys(window, ("id", "microsteps", "batches"))
        name = _name(window["id"], "window id")
        if name in names:
            raise InputError("duplicate window id: " + name)
        names.add(name)
        steps = _int(window["microsteps"], "microsteps", 1, MAX_BATCHES)
        batches = window["batches"]
        if not isinstance(batches, list):
            raise InputError("batches must be a list")
        batch_count += len(batches)
        if batch_count > MAX_BATCHES or steps * world > MAX_BATCHES:
            raise InputError("ledger exceeds 50000 batches or declared slots")
        slots = set()
        rows = []
        for batch in batches:
            _keys(batch, ("rank", "microstep", "targets", "reduction", "backward_scale"))
            rank = _int(batch["rank"], "rank", 0, world - 1)
            step = _int(batch["microstep"], "microstep", 0, steps - 1)
            slot = (rank, step)
            if slot in slots:
                raise InputError(f"duplicate rank/microstep in window {name}: {slot}")
            slots.add(slot)
            count = _int(batch["targets"], "targets")
            reduction = batch["reduction"]
            if reduction not in ("mean", "sum"):
                raise InputError("reduction must be mean or sum")
            if reduction == "mean" and count == 0:
                raise InputError("zero-target mean is undefined; declare sum with zero targets")
            scale = _ratio(batch["backward_scale"], "backward_scale")
            coefficient = scale / divisor
            if reduction == "mean":
                coefficient /= count
            rows.append((rank, step, count, coefficient, reduction))
        if len(slots) != world * steps:
            raise InputError(f"incomplete rank/microstep coverage in window {name}: "
                             f"{len(slots)} of {world * steps} slots")
        total = sum(row[2] for row in rows)
        if total == 0:
            raise InputError("global token mean is undefined for zero targets: " + name)
        target = Fraction(1, total)
        mass = Fraction(0)
        positive = Fraction(0)
        negative = Fraction(0)
        table = []
        for rank, step, count, coefficient, reduction in sorted(rows):
            delta = count * (coefficient - target)
            mass += count * coefficient
            positive += max(delta, 0)
            negative += max(-delta, 0)
            if any(v.numerator.bit_length() + v.denominator.bit_length() > 8192
                   for v in (mass, positive, negative)):
                raise InputError("exact arithmetic budget exceeded; split the ledger")
            if count:
                # This is the replacement scale, not a multiplicative factor.
                replacement = target * divisor
                if reduction == "mean":
                    replacement *= count
            else:
                replacement = None
            table.append({"rank": rank, "microstep": step, "targets": count,
                          "coefficient": _fmt(coefficient),
                          "target_coefficient": _fmt(target),
                          "relative_weight": _fmt(coefficient / target) if count else None,
                          "replacement_backward_scale": _fmt(replacement) if count else None,
                          "witness_loss": None})
        equivalent = positive == 0 and negative == 0
        # For scalar losses independently bounded in [0,1], the extrema of
        # the linear discrepancy occur at cube vertices. Pick the larger side.
        sign = 1 if positive >= negative else -1
        witness_actual = Fraction(0)
        witness_target = Fraction(0)
        for row in table:
            coefficient = Fraction(row["coefficient"])
            loss = int(sign * (coefficient - target) > 0 and row["targets"] > 0)
            row["witness_loss"] = loss
            witness_actual += row["targets"] * coefficient * loss
            witness_target += row["targets"] * target * loss
        results.append({"id": name, "total_targets": total,
                        "equivalent_for_all_target_contributions": equivalent,
                        "total_weight_mass": _fmt(mass),
                        "max_scalar_loss_gap_on_unit_interval": _fmt(max(positive, negative)),
                        "witness": {"declared_loss": _fmt(witness_actual),
                                    "token_mean_loss": _fmt(witness_target),
                                    "difference": _fmt(witness_actual - witness_target)},
                        "batches": table})
    return {"version": 1, "scope": "declared arithmetic only, not observed gradients",
            "equivalent": all(w["equivalent_for_all_target_contributions"] for w in results),
            "windows": results}
