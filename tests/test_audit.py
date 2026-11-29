import copy
from fractions import Fraction
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from accumcheck import InputError, audit, load_ledger

ROOT = Path(__file__).resolve().parents[1]


def make(counts, scales=None, world=1, reduction="mean", divisor=1):
    steps = len(counts) // world
    if scales is None:
        scales = [1] * len(counts)
    return {"version": 1, "world_size": world, "sync_divisor": divisor,
            "windows": [{"id": "u", "microsteps": steps, "batches": [
                {"rank": i // steps, "microstep": i % steps, "targets": n,
                 "reduction": reduction, "backward_scale": str(s)}
                for i, (n, s) in enumerate(zip(counts, scales))]}]}


class ArithmeticTests(unittest.TestCase):
    def test_unequal_means(self):
        report = audit(make([1, 9], ["1/2", "1/2"]))
        self.assertFalse(report["equivalent"])
        w = report["windows"][0]
        self.assertEqual(w["total_weight_mass"], "1")
        self.assertEqual([r["relative_weight"] for r in w["batches"]], ["5", "5/9"])
        self.assertEqual(w["max_scalar_loss_gap_on_unit_interval"], "2/5")
        self.assertEqual(w["witness"]["difference"], "2/5")

    def test_equal_means(self):
        self.assertTrue(audit(make([4, 4], ["1/2"] * 2))["equivalent"])

    def test_reweighted_means(self):
        self.assertTrue(audit(make([1, 9], ["1/10", "9/10"]))["equivalent"])

    def test_sum(self):
        self.assertTrue(audit(make([1, 9], ["1/10"] * 2, reduction="sum"))["equivalent"])

    def test_rank_means_are_not_global_mean(self):
        self.assertFalse(audit(make([1, 9], world=2, divisor=2))["equivalent"])

    def test_ddp_compensated_sum(self):
        self.assertTrue(audit(make([1, 9], ["1/5"] * 2, world=2,
                                   divisor=2, reduction="sum"))["equivalent"])

    def test_partial_window(self):
        w = audit(make([3], ["1/4"]))["windows"][0]
        self.assertEqual(w["total_weight_mass"], "1/4")
        self.assertEqual(w["max_scalar_loss_gap_on_unit_interval"], "3/4")
        self.assertEqual(w["witness"]["difference"], "-3/4")

    def test_zero_target_sum_has_no_influence(self):
        r = audit(make([0, 5], [100, "1/5"], reduction="sum"))
        self.assertTrue(r["equivalent"])
        self.assertIsNone(r["windows"][0]["batches"][0]["relative_weight"])

    def test_replacement_scales_repair_every_slot(self):
        data = make([1, 9, 4, 7], [0, 3, "1/3", "1/8"], world=2, divisor=2)
        data["windows"][0]["batches"][2]["reduction"] = "sum"
        report = audit(data)
        for raw, row in zip(data["windows"][0]["batches"], report["windows"][0]["batches"]):
            raw["backward_scale"] = row["replacement_backward_scale"]
        self.assertTrue(audit(data)["equivalent"])

    def test_order_independent(self):
        data = make([1, 3, 4, 7], ["1/2"] * 4, world=2, divisor=2)
        expected = audit(data)
        data["windows"][0]["batches"].reverse()
        self.assertEqual(audit(data), expected)

    def test_windows_not_pooled(self):
        data = make([2])
        other = make([9], [1])["windows"][0]
        other["id"] = "v"
        data["windows"].append(other)
        self.assertTrue(audit(data)["equivalent"])

    def test_random_exact_oracle(self):
        rng = random.Random(7702)
        for _ in range(250):
            counts = [rng.randint(1, 8) for _ in range(rng.randint(1, 6))]
            scales = [Fraction(rng.randint(0, 4), rng.randint(1, 7)) for _ in counts]
            reduction = rng.choice(["mean", "sum"])
            divisor = rng.randint(1, 4)
            data = make(counts, scales, reduction=reduction, divisor=divisor)
            w = audit(data)["windows"][0]
            coefficients = [s / divisor / (n if reduction == "mean" else 1)
                            for n, s in zip(counts, scales)]
            # Independent finite cube enumeration, not the implementation's
            # positive/negative aggregate formula.
            gaps = []
            for bits in itertools.product([0, 1], repeat=len(counts)):
                actual = sum(n * c * b for n, c, b in zip(counts, coefficients, bits))
                desired = Fraction(sum(n * b for n, b in zip(counts, bits)), sum(counts))
                gaps.append(abs(actual - desired))
            self.assertEqual(Fraction(w["max_scalar_loss_gap_on_unit_interval"]), max(gaps))
            self.assertEqual(w["equivalent_for_all_target_contributions"], max(gaps) == 0)
            self.assertEqual(abs(Fraction(w["witness"]["difference"])), max(gaps))

    def test_every_correct_normalization(self):
        for world in (1, 2, 4):
            for steps in (1, 2, 3):
                counts = list(range(1, world * steps + 1))
                total = sum(counts)
                scales = [Fraction(world * n, total) for n in counts]
                self.assertTrue(audit(make(counts, scales, world, divisor=world))["equivalent"])


class ValidationTests(unittest.TestCase):
    def test_invalid_top_levels(self):
        for value in (None, [], {}, {"version": 2}, True):
            with self.subTest(value=value), self.assertRaises(InputError):
                audit(value)

    def test_invalid_integer_fields(self):
        for key, values in {"world_size": [0, -1, True, 1.0, 1025],
                            "version": [True, 2, "1"]}.items():
            for value in values:
                data = make([1])
                data[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(InputError):
                    audit(data)

    def test_invalid_scales(self):
        for value in (True, None, [], {}, "NaN", "Inf", "1/0", "-1", "1e3", 0.5,
                      "1" * 65, "1000000000001"):
            data = make([1])
            data["windows"][0]["batches"][0]["backward_scale"] = value
            with self.subTest(value=value), self.assertRaises(InputError):
                audit(data)

    def test_invalid_batch_fields(self):
        cases = [("rank", -1), ("rank", 1), ("microstep", 1), ("targets", True),
                 ("targets", -1), ("targets", 1.2), ("targets", 10**12 + 1),
                 ("reduction", "median"), ("reduction", []), ("targets", 0)]
        for key, value in cases:
            data = make([1])
            data["windows"][0]["batches"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(InputError):
                audit(data)

    def test_grid_coverage(self):
        for mutate in (lambda b: b.pop(), lambda b: b.append(copy.deepcopy(b[0]))):
            data = make([1, 3], world=2)
            mutate(data["windows"][0]["batches"])
            with self.assertRaises(InputError):
                audit(data)

    def test_unknown_fields(self):
        for level in (0, 1, 2):
            data = make([1])
            obj = data if level == 0 else data["windows"][0]
            if level == 2:
                obj = obj["batches"][0]
            obj["typo"] = 1
            with self.assertRaises(InputError):
                audit(data)

    def test_duplicate_window(self):
        data = make([1])
        data["windows"].append(copy.deepcopy(data["windows"][0]))
        with self.assertRaises(InputError):
            audit(data)

    def test_zero_total(self):
        with self.assertRaises(InputError):
            audit(make([0], reduction="sum"))

    def test_divisor(self):
        for value in (0, -1, True, "0/2"):
            data = make([1])
            data["sync_divisor"] = value
            with self.assertRaises(InputError):
                audit(data)

    def test_json_rejects_ambiguity(self):
        for text in ('{"a":1,"a":2}', '{"a":{"b":0,"b":1}}', 'NaN', 'Infinity',
                     '1.0', '{', '[[]', '[1e2]'):
            with self.subTest(text=text), self.assertRaises(InputError):
                load_ledger(text)

    def test_exact_decimals(self):
        self.assertTrue(audit(make([5, 5], ["0.5"] * 2))["equivalent"])

    def test_resource_limits(self):
        for change in (lambda d: d.update(windows=[]),
                       lambda d: d["windows"][0].update(microsteps=50001),
                       lambda d: d["windows"][0].update(id=""),
                       lambda d: d["windows"][0].update(batches=None)):
            data = make([1])
            change(data)
            with self.assertRaises(InputError):
                audit(data)
        with self.assertRaises(InputError):
            load_ledger(" " * (8 * 1024 * 1024 + 1))
        data = make([1], ["1/1000000000000000001"])
        with self.assertRaises(InputError):
            audit(data)

    def test_missing_fields(self):
        for level in (0, 1, 2):
            data = make([1])
            obj = data if level == 0 else data["windows"][0]
            if level == 2:
                obj = obj["batches"][0]
            obj.pop(next(iter(obj)))
            with self.assertRaises(InputError):
                audit(data)

    def test_arithmetic_budget(self):
        # Pairwise prime denominators force the running denominator to grow.
        primes = []
        for candidate in range(10000, 17000):
            if all(candidate % k for k in range(2, int(candidate ** 0.5) + 1)):
                primes.append(candidate)
        data = make([1] * len(primes), ["1/" + str(p) for p in primes])
        with self.assertRaisesRegex(InputError, "arithmetic budget"):
            audit(data)

    def test_global_zero_with_multiple_ranks(self):
        with self.assertRaises(InputError):
            audit(make([0, 0], world=2, reduction="sum"))

    def test_invalid_name_and_window_shape(self):
        for bad in (None, [], True, "x" * 129):
            data = make([1])
            data["windows"][0]["id"] = bad
            with self.assertRaises(InputError):
                audit(data)
        data = make([1])
        data["windows"][0]["batches"][0]["backward_scale"] = "not-a-rational"
        with self.assertRaises(InputError):
            audit(data)

    def test_window_and_batch_count_limits(self):
        data = make([1])
        data["windows"] = [copy.deepcopy(data["windows"][0]) for _ in range(10001)]
        with self.assertRaises(InputError):
            audit(data)
        data = make([1])
        data["windows"][0]["batches"] *= 50001
        with self.assertRaises(InputError):
            audit(data)

    def test_no_mutation(self):
        data = make([1, 9], ["1/2"] * 2)
        before = copy.deepcopy(data)
        audit(data)
        self.assertEqual(data, before)


class CliTests(unittest.TestCase):
    def cli(self, *args, input=None):
        return subprocess.run([sys.executable, "-m", "accumcheck", *args],
                              cwd=ROOT, input=input, capture_output=True)

    def test_examples(self):
        for name, code in (("unequal-means", 1), ("token-normalized", 0),
                           ("ddp-rank-means", 1), ("ddp-global-sums", 0),
                           ("partial-window", 1)):
            result = self.cli("examples/" + name + ".json", "--json")
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertEqual(json.loads(result.stdout)["equivalent"], code == 0)

    def test_text_output(self):
        result = self.cli("examples/unequal-means.json")
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"relative target weight 5", result.stdout)
        self.assertIn(b"replacement backward_scale 1/10", result.stdout)

    def test_oversized_input(self):
        result = self.cli("-", input=b" " * (8 * 1024 * 1024 + 1))
        self.assertEqual(result.returncode, 2)

    def test_stdin(self):
        result = self.cli("-", "--json", input=json.dumps(make([1])).encode())
        self.assertEqual(result.returncode, 0)

    def test_bad_input(self):
        for raw in (b'{}', b'\xff', b'{', b'NaN'):
            result = self.cli("-", input=raw)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b'Traceback', result.stderr)

    def test_missing_file(self):
        self.assertEqual(self.cli("/not/a/real/ledger.json").returncode, 2)

    def test_terminal_controls_escaped(self):
        data = make([1])
        data["windows"][0]["id"] = "\x1b[31msecret\nline"
        result = self.cli("-", input=json.dumps(data).encode())
        self.assertNotIn(b'\x1b', result.stdout)
        self.assertIn(b'\\u001b', result.stdout)


if __name__ == "__main__":
    unittest.main()
