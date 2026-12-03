# CurveK: Throughput-Curve Estimation for Batched Speculative Decoding

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![vLLM](https://img.shields.io/badge/vLLM-V1%20(0.11.0)-blue)](https://github.com/vllm-project/vllm)

**Language: English | [中文](README_CN.md)**

Official minimal production implementation of **CurveK**, a lightweight dynamic draft-length controller for batched speculative decoding in **vLLM V1**.

## Overview

In batched speculative decoding, heterogeneous requests share a common draft length $k$ while exhibiting very different token-acceptance depths. CurveK dynamically selects the batch-level draft length $k \in \{0, 1, \ldots, K\}$ at each decoding step by directly maximizing the estimated batch throughput curve:

```text
R(k) = (1 + mean_i min(k, Z_i)) / (1 + k * c_r)
```

- **`Z_i`**: per-request EWMA estimate of accepted draft depth, updated strictly from verifier feedback already returned by vLLM (with a $+1$ right-censoring correction whenever a request accepts all $k < K$ proposed tokens).
- **`c_r`**: drafter-to-target single-forward cost ratio ($c_d / c_t$).
- **`k = 0`**: disables speculative drafting for that step (falls back to vanilla decoding with periodic probing).

CurveK requires **no additional training**, **no changes to target verification**, and adds negligible scheduler-side overhead.

## Repository Layout

- `curvek_patches/vllm/`: drop-in overlay for vLLM V1 (`vllm==0.11.0`):
  - `v1/spec_decode/curvek_controller.py`: `CurveKController` and throughput-curve maximizer.
  - `v1/core/sched/scheduler.py` & `output.py`: scheduler-side draft-depth selection and verifier feedback update.
  - `v1/spec_decode/eagle.py`, `ngram_proposer.py`, `v1/worker/gpu_model_runner.py`, `envs.py`, `model_executor/models/qwen3_moe.py`: runtime integration patches.
- `scripts/curvek_smoke.py`: reproducible vLLM V1 benchmark entrypoint (`curvek`, `vanilla`, `static_k_*`, `stock_ngram`).
- `scripts/measure_cr.py`: micro-benchmark for calibrating the drafter/target cost ratio $c_r = c_d / c_t$.
- `docs/CURVEK_INTERFACE.md`: runtime environment variables and interface reference.
- `tests/test_curvek_controller.py`: CPU unit tests for `CurveKController`.

## Installation

Install `vllm==0.11.0` in a CUDA Python environment (Python 3.10+), then install the auxiliary inference dependencies:

```bash
pip install -r requirements_vllm_infer.txt
```

## Quick Start

### 1. Calibrate the Cost Ratio `c_r` (Optional)

For EAGLE-3 drafters on 8B/70B targets, $c_r = 0.08$ is a strong default. To profile $c_r$ directly for a target–drafter pair on your GPU:

```bash
python scripts/measure_cr.py \
  --target /path/to/target_model \
  --drafter /path/to/draft_model \
  --output ./results/cr_micro_bench/result.json
```

### 2. Run the vLLM V1 Benchmark

`scripts/curvek_smoke.py` applies the `curvek_patches/vllm` overlay onto the installed vLLM 0.11.0 package and runs a timed batched generation benchmark:

```bash
python scripts/curvek_smoke.py \
  --model /path/to/target_model \
  --patches-dir curvek_patches/vllm \
  --output-json ./results/curvek.json \
  --data-source sharegpt \
  --data-path /path/to/prompts.jsonl \
  --drafter eagle3 \
  --eagle-model-path /path/to/eagle3_draft_model \
  --mode curvek \
  --num-spec-tokens 7 \
  --curvek-cost-ratio 0.08 \
  --curvek-rounding floor
```

Supported modes:

| Mode | Description |
| --- | --- |
| `curvek` | Dynamic draft depth selected by CurveK |
| `vanilla` | Standard autoregressive decoding (no speculation) |
| `static_k_1` ... `static_k_7` | Fixed draft depth baselines |
| `stock_ngram` | Fixed-width n-gram speculative decoding baseline |

### 3. Runtime Environment Variables

When running vLLM directly with the `curvek_patches/vllm` overlay applied, CurveK is controlled via environment variables (see [`docs/CURVEK_INTERFACE.md`](docs/CURVEK_INTERFACE.md)):

```bash
export VLLM_CURVEK_ENABLE=1
export VLLM_CURVEK_COST_RATIO=0.08
export VLLM_CURVEK_ROUNDING=floor
export VLLM_CURVEK_ALPHA=0.5
# Optional diagnostic trace (leave unset for production throughput serving):
# export VLLM_CURVEK_HISTORY_PATH=/path/to/curvek_history.jsonl
```

### 4. Input & Output Format

`scripts/curvek_smoke.py` accepts JSONL (one record per line) or JSON (array, single object, or an object containing `questions`, `data`, or `examples`). Supported prompt schemas include:

- ShareGPT / conversation list: `{"conversations": [{"from": "human", "value": "..."}, ...]}`
- Direct prompt: `{"prompt": "..."}`
- Question field: `{"question": "..."}`
- Instruction + input: `{"instruction": "...", "input": "..."}`
- Plain text: `{"text": "..."}`

Benchmark summaries written to `--output-json` include `tokens_per_sec`, `decode_throughput`, `curvek_enabled`, `history_path`, optional `controller_summary`, and prompt/output hashes for cross-arm consistency verification.

### 5. CPU Unit Tests

Verify the core controller logic without a GPU:

```bash
pytest tests -v
```

## Citation

If you find this repository helpful, please consider citing our paper:

```bibtex
@article{wang2026curvek,
  title   = {CurveK: Throughput-Curve Estimation for Batched Speculative Decoding},
  author  = {Wang, Guanghui and Ma, Ting and Yang, Zhiyong and Wang, Zitai and Liu, Meizhen and Li, Jinfeng and Huang, Longtao and Xue, Hui and Hong, Haiwen and Xu, Qianqian and Huang, Qingming},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).
