# accumcheck

Check whether your declared gradient-accumulation arithmetic weights every valid prediction target equally, across microbatches and data-parallel ranks.

No GPU, PyTorch, service, credentials or runtime dependencies. Python 3.10+.

Averaging two mean losses is not a global token mean when one microbatch has one target and the other has nine. The short batch gets five times its intended weight. `accumcheck` turns a small, explicit reduction ledger into exact coefficients, replacement scales and a scalar counterexample.

This is an arithmetic audit of **what you declare**, not an inspector of your training loop. A matching report does not establish that your framework executed the ledger or that training matches bit for bit.

## Run

```sh
python -m pip install .
accumcheck examples/unequal-means.json
accumcheck examples/ddp-global-sums.json --json
```

Or run from the checkout without installing:

```sh
python -m accumcheck examples/unequal-means.json --json
```

The first example exits 1 and reports:

```text
Declared arithmetic only. No model or gradients were inspected.
MISMATCH "update-1": 10 targets; weight mass 1; max [0,1] scalar gap 2/5
  rank 0 step 0: relative target weight 5; replacement backward_scale 1/10
  rank 0 step 1: relative target weight 5/9; replacement backward_scale 9/10
  Use --json for the scalar counterexample and complete coefficients.
```

A weight mass of 1 does not mean the individual targets have the right weights.

Exit codes: 0 means coefficient match, 1 means a coefficient mismatch, 2 means invalid or incomplete input. No files are changed. `-` reads JSON from standard input.

## Ledger

```json
{
  "version": 1,
  "world_size": 1,
  "sync_divisor": 1,
  "windows": [{
    "id": "update-1",
    "microsteps": 2,
    "batches": [
      {"rank": 0, "microstep": 0, "targets": 1,
       "reduction": "mean", "backward_scale": "1/2"},
      {"rank": 0, "microstep": 1, "targets": 9,
       "reduction": "mean", "backward_scale": "1/2"}
    ]
  }]
}
```

Each window is one optimizer update, not a logging interval. Rank and microstep are zero-based. Include every rank/microstep slot exactly once. Missing or repeated slots are input errors rather than an apparently clean audit. Each window may have a different number of microsteps, so the final partial accumulation window is representable.

- `targets`: count of loss-contributing targets **after** shifts, padding masks and ignore rules. For causal language modeling, this is often not the input-token count. The tool does not infer it from sequences.
- `reduction`: `mean` divides that batch's summed target loss by `targets`; `sum` does not. An empty mean is undefined and rejected. A zero-target sum is allowed and is assumed to contribute exactly zero.
- `backward_scale`: total scalar multiplier applied to that batch's reduced loss or gradient before synchronization. Include accumulation division, explicit loss multipliers and any other common scalar division. Represent exact nonnegative values as integers or strings such as `"1/8"` or `"0.125"`. JSON floats are rejected so rounding cannot silently change the audit.
- `sync_divisor`: final divisor applied to the summed rank contributions. Declare world size for an arithmetic-mean rank reduction, or 1 for a rank sum. Do not assume a particular framework's behavior. Gradient-accumulation and synchronization conventions must be established from your actual setup.

Record the intended effective arithmetic, not a raw AMP loss scale that will later be undone. If a multiplier is canceled by unscaling, omit that canceled pair. If different parameters synchronize differently, this single-divisor model does not represent your run.

## What it computes

Let `N` be the number of valid targets across all ranks and microsteps in one update, `n_i` the target count in batch `i`, `s_i` its declared multiplier and `D` the synchronization divisor.

The effective per-target coefficient is:

- mean reduction: `c_i = s_i / (n_i * D)`;
- sum reduction: `c_i = s_i / D`.

The target coefficient is `1 / N`. Equality for every nonempty batch is necessary and sufficient for equality of the declared linear combination **for all possible per-target contributions**. A mismatch does not prove an actual observed gradient differed: contributions can cancel or be zero.

The JSON report contains:

- each batch's exact coefficient and relative target weight;
- total weight mass, which catches under/over-scaling but cannot alone detect unequal weighting;
- a **replacement** `backward_scale` for each nonempty batch, not a multiplier to apply on top of the old scale;
- the largest absolute scalar-loss discrepancy when every individual target loss lies in `[0,1]`, and a concrete assignment that attains it. The report's `witness_loss` assigns the same scalar value to every target in that batch. These are constructed numbers, not observed losses and not a gradient-norm bound.

All calculations use rational arithmetic. For discrepancies `d_i = n_i * (c_i - 1/N)`, the extremal scalar gap is `max(sum(max(d_i,0)), sum(max(-d_i,0)))`. The tests independently enumerate all binary batch-loss assignments for 250 seeded random cases.

For mean reduction the replacement scale is `D*n_i/N`; for sum reduction it is `D/N`. The tool does not patch your training loop. Check your synchronization, masking and partial-window semantics before applying a scale.

## Multi-rank and partial-window examples

| Example | Declared arithmetic | Result |
|---|---|---|
| `unequal-means.json` | Equal average of unequal microbatch means | Mismatch |
| `token-normalized.json` | Microbatch means weighted by valid targets | Match |
| `ddp-rank-means.json` | Two rank-local means averaged with unequal counts | Mismatch |
| `ddp-global-sums.json` | Rank sums scaled by world size / global count before rank averaging | Match |
| `partial-window.json` | One remaining microbatch still divided by four | Mismatch |

For a real run, instrument counts and the effective scales at each update boundary, then build this explicit ledger. There is no automatic framework adapter in v0.1. Do not export token contents or model weights: the tool needs counts and scalar arithmetic only. It cannot detect omitted optimizer updates that are not declared at all.

## Library

```python
from accumcheck import audit, load_ledger

with open("examples/unequal-means.json", encoding="utf-8") as stream:
    report = audit(load_ledger(stream.read()))
assert report["equivalent"] is False
```

## Limits

The target is an **unweighted global target mean**. Per-example means, class-weight-normalized cross entropy, intentional curriculum weights and multiple objectives need a different target model. Do not interpret a mismatch as a bug when unequal weighting is intended.

No gradient tensors, model execution, framework interception, optimizer simulation, source-code linting or training-result guarantees. This model excludes gradient clipping, nonlinear hooks, compression, parameter-specific synchronization, optimizer state, dropout, batch normalization and floating-point reduction effects. It assumes linear accumulation and one common final synchronization divisor.

Input limits: 8 MiB JSON, 50,000 batches total, at most 1,024 ranks, at most 10,000 update windows and 50,000 declared slots per window. Counts are integers up to `10^12`; exact scalar strings have at most 64 characters and denominators at most `10^18`. Accumulated rational values have an 8,192-bit numerator-plus-denominator budget. Duplicate keys, unknown fields, nonfinite values, zero global counts and incomplete grids reject. Input order does not affect a window's batch report. These bounds are not an adversarial sandbox.

## Tests

```sh
python -m unittest discover -s tests -v
```

Includes exact arithmetic cases, multi-rank normalization, zero-target sums, partial windows, input validation, deterministic witnesses, replacement-scale repair, CLI exit codes and an independent finite-cube oracle. No framework or GPU equivalence claim follows from these tests.

## Prior work and scope

The normalization problem is established, not a new bug discovery:

- [Hugging Face: Fixing Gradient Accumulation](https://huggingface.co/blog/gradient_accumulation) explains why averaging microbatch means is wrong for variable target counts.
- [Unsloth's report](https://unsloth.ai/blog/gradient) describes the practical loss discrepancy and normalization fix.
- [Zach Mueller's reproduction](https://muellerzr.github.io/blog/gradient_accumulation_part2.html) explains the per-batch denominator issue.
- [xorl's distributed normalization](https://togethercomputer.github.io/xorl/loss-functions/gradient-accumulation/) documents global valid-target counting and rank scaling.
- [gradaccumbias](https://github.com/v-code01/gradaccumbias) provides a mathematical/PyTorch demonstration of variable-count bias. This tool does not claim the formula as novel.
- [TrainTools](https://github.com/AparajeetS/Traintools) covers live training diagnostics. This tool instead checks an explicit offline rank-by-microstep arithmetic ledger, without PyTorch.

The contribution here is a small reusable ledger checker with completeness validation, exact coefficients, repair scales and a bounded scalar counterexample, not a replacement trainer.

MIT license.
