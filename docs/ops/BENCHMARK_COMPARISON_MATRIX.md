# Benchmark Comparison Matrix

`scripts/capture/compare_matrix.py` creates a comparison only after the
declared participants have been paired on the facts that make their timings
meaningful. It is deliberately separate from `compare_engines.py`: the latter
keeps the historical fixed Daft/DJ table; this tool supports arbitrary chain,
engine, and architecture combinations.

## Result Metadata

A task may declare a stable comparison identity:

```json
"comparison": {
  "family": "text_neardup_minhash_lsh",
  "variant": "native",
  "semantic_contract": "expected_ids"
}
```

`run_perf_suite.py` writes it to every result. `run_perf_rounds.py` preserves
it, together with the frozen fixture bundle, input fingerprint, code SHA, and
architecture. Legacy tasks remain usable: their family defaults to the task
name and their variant to `default`.

## Built-in Templates

`configs/comparison_matrix.json` has reusable templates:

| Template | Members that should vary | Required lock | Mandatory pairing facts |
|---|---|---|---|
| `daft_native_vs_optimized` | `variant` | `engine_best` | family, architecture, frozen input, code SHA |
| `dual_engine` | engine | `fair_e2e` | family, architecture, frozen input, code SHA |
| `cross_arch` | architecture | `arch_fair` | family, engine, variant, frozen input, code SHA |

`input_identity` prefers a verified fixture bundle SHA and otherwise uses the
runner input fingerprint. Row count alone is never a pairing key. Lock status
must be `pass` or `warn`; a `fail`, missing profile, missing input identity, or
code revision prevents a ratio from being emitted.

## Add A Custom Scenario

Add a scenario using one of the templates. Selectors can use `task`, `engine`,
`arch`, `family`, and `variant`.

```json
"my_daft_native_vs_opt": {
  "template": "daft_native_vs_optimized",
  "members": [
    {"name": "native", "selector": {"family": "my_pipeline", "engine": "daft_ray", "variant": "native"}},
    {"name": "optimized", "selector": {"family": "my_pipeline", "engine": "daft_ray", "variant": "optimized"}}
  ]
}
```

The first member is the denominator: the report prints
`second_member/first_member`. `semantic_contract` documents the required
functional evidence. `same_expected_output` additionally requires equal output
row counts; `per_member_expected_ids` is appropriate for a divergent algorithm
whose separate golden result verifies its own expected IDs.

## Run It

```bash
PY="$(bash scripts/env/resolve_py.sh)"

# One declared comparison.
$PY scripts/capture/compare_matrix.py \
  /path/to/arm-results /path/to/x86-results \
  --scenario text_neardup_minhash_lsh_dual_engine \
  --out-json comparison.json --out-md comparison.md

# Every scenario in a custom matrix.
$PY scripts/capture/compare_matrix.py /path/to/results \
  --config configs/comparison_matrix.json --all
```

Independent result files for the same member and matching facts are aggregated
by median. Their input and output row counts must be identical; otherwise the
comparison is rejected. Mixed directories are normal: records with a different
lock profile, such as `smoke` next to `fair_e2e`, are excluded by the selected
scenario rather than contaminating its median.

When x86 data is unavailable, a cross-architecture scenario reports
`incomplete` and exits with status 2. It never turns the ARM-only record into a
cross-architecture conclusion.
