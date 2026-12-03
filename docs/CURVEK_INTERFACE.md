# CurveK Interface

This branch exposes one production method: CurveK. Research-time controller
variants, estimator experiments, and diagnostic aliases have been removed from
the active patch path.

## Patch Overlay

Use `curvek_patches/vllm` as the vLLM overlay root. The public controller file
is `curvek_patches/vllm/v1/spec_decode/curvek_controller.py`, and vLLM enables
it through the scheduler patch in `curvek_patches/vllm/v1/core/sched/scheduler.py`.

## Runtime Environment

Set these before starting vLLM with a supported speculative drafter:

```bash
export VLLM_CURVEK_ENABLE=1
export VLLM_CURVEK_COST_RATIO=0.08
export VLLM_CURVEK_ROUNDING=floor
export VLLM_CURVEK_ALPHA=0.5
# Optional benchmark/debug trace. Leave unset for production serving.
export VLLM_CURVEK_HISTORY_PATH=/path/to/curvek_history.jsonl
```

`VLLM_CURVEK_COST_RATIO` is the drafter/target single-forward cost ratio used in
CurveK's fixed objective:

```text
R(k) = (1 + mean_i min(k, Z_i)) / (1 + k * c_r)
```

The controller searches `k=0..k_max`. `k=0` disables drafting for that step.

## Benchmark Entry

Use the smoke benchmark for repeatable validation:

```bash
python scripts/curvek_smoke.py \
  --patches-dir curvek_patches/vllm \
  --mode curvek \
  --drafter eagle3 \
  --num-spec-tokens 7 \
  --curvek-cost-ratio 0.08 \
  --curvek-rounding floor \
  --output-json /path/to/curvek.json
```

Validation modes retained in this clean branch:

- `curvek`: CurveK enabled.
- `stock_ngram`: same speculative width with CurveK disabled.
- `vanilla`: no speculative decoding.
- `static_k_1` ... `static_k_7`: fixed-width sanity baselines.

## Output Schema

Result JSON includes `curvek_enabled`, `history_path`, `tokens_per_sec`,
and `decode_throughput`. `controller_summary` is populated only when a history
path is explicitly provided. The sidecar samples JSONL records prompt/output
hashes for cross-arm consistency checks.
