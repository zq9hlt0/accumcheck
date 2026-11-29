"""Command-line entry point. Exit 0: equivalent; 1: mismatch; 2: invalid input."""
import argparse
import json
import sys
from pathlib import Path
from .core import MAX_BYTES, InputError, audit, load_ledger


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit declared gradient-accumulation loss weights, offline.")
    parser.add_argument("ledger", help="JSON ledger path, or - for standard input")
    parser.add_argument("--json", action="store_true", help="print exact machine-readable report")
    args = parser.parse_args(argv)
    try:
        if args.ledger == "-":
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        else:
            with Path(args.ledger).open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise InputError("ledger exceeds 8 MiB")
        report = audit(load_ledger(raw.decode("utf-8")))
    except (InputError, OSError, UnicodeError, RecursionError) as exc:
        print("accumcheck: invalid input: " + str(exc), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        print("Declared arithmetic only. No model or gradients were inspected.")
        for window in report["windows"]:
            status = "MATCH" if window["equivalent_for_all_target_contributions"] else "MISMATCH"
            # Escape control characters in untrusted labels before terminal output.
            label = json.dumps(window["id"], ensure_ascii=True)
            print(f"{status} {label}: {window['total_targets']} targets; "
                  f"weight mass {window['total_weight_mass']}; "
                  f"max [0,1] scalar gap {window['max_scalar_loss_gap_on_unit_interval']}")
            if status == "MISMATCH":
                for row in window["batches"]:
                    if row["targets"] and row["relative_weight"] != "1":
                        print(f"  rank {row['rank']} step {row['microstep']}: "
                              f"relative target weight {row['relative_weight']}; "
                              f"replacement backward_scale {row['replacement_backward_scale']}")
                print("  Use --json for the scalar counterexample and complete coefficients.")
    return 0 if report["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
