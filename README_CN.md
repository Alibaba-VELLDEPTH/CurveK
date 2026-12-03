# CurveK: 面向批处理投机解码的吞吐曲线估计

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![vLLM](https://img.shields.io/badge/vLLM-V1%20(0.11.0)-blue)](https://github.com/vllm-project/vllm)

**语言 / Language：[English](README.md) | 中文**

论文 **《CurveK: Throughput-Curve Estimation for Batched Speculative Decoding》** 的极简生产版 **vLLM V1** 官方实现。

## 简介

在批处理（batched）投机解码场景下，同一 batch 中不同请求的接受长度差异显著，但共享同一个 draft 长度 $k$。CurveK 在每个 decode step 上直接最大化估计的 batch 吞吐曲线，动态选择最优 draft 深度 $k \in \{0, 1, \ldots, K\}$：

```text
R(k) = (1 + mean_i min(k, Z_i)) / (1 + k * c_r)
```

- **`Z_i`**：请求 $i$ 的近期接受深度 EWMA 估计，直接复用 vLLM verifier 已返回的接受长度反馈（当接受深度达到当前提议上限 $k < K$ 时施加 $+1$ 右删失修正）。
- **`c_r`**：draft 模型与 target 模型的单步前向开销比（$c_d / c_t$）。
- **`k = 0`**：该 step 自动关闭投机（回退到普通解码，并按固定间隔探测恢复）。

CurveK **无需额外训练**、**不修改 target 验证流程**，可直接以轻量级 overlay 方式集成到 vLLM V1 调度器中。

## 目录结构

- `curvek_patches/vllm/`：面向 `vllm==0.11.0` 的 V1 overlay 补丁：
  - `v1/spec_decode/curvek_controller.py`：CurveK 核心控制器与吞吐曲线寻优实现。
  - `v1/core/sched/scheduler.py`、`output.py`：调度器侧 draft 深度选择与 verifier 反馈更新。
  - `v1/spec_decode/eagle.py`、`ngram_proposer.py`、`v1/worker/gpu_model_runner.py`、`envs.py`、`model_executor/models/qwen3_moe.py`：运行时集成补丁。
- `scripts/curvek_smoke.py`：可复现的 vLLM V1 benchmark 入口（支持 `curvek`、`vanilla`、`static_k_*`、`stock_ngram`）。
- `scripts/measure_cr.py`：用于实测 target/draft 成本比 $c_r = c_d / c_t$ 的微基准脚本。
- `docs/CURVEK_INTERFACE.md`：运行时环境变量与接口说明。
- `tests/test_curvek_controller.py`：`CurveKController` 的 CPU 单元测试。

## 环境安装

在已安装 `vllm==0.11.0` 的 CUDA Python 环境（Python 3.10+）中安装辅助依赖：

```bash
pip install -r requirements_vllm_infer.txt
```

## 快速开始

### 1. 测量成本比 `c_r`（可选）

对于 8B/70B 目标模型搭配 EAGLE-3 drafter，默认 `c_r = 0.08` 即可取得稳定效果。如需针对特定模型对与硬件实测 $c_r$：

```bash
python scripts/measure_cr.py \
  --target /path/to/target_model \
  --drafter /path/to/draft_model \
  --output ./results/cr_micro_bench/result.json
```

### 2. 运行 vLLM V1 Benchmark

`scripts/curvek_smoke.py` 会将 `curvek_patches/vllm` 应用到当前环境的 vLLM 0.11.0 安装目录并运行批处理吞吐评测：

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

支持的模式：

| 模式 | 含义 |
| --- | --- |
| `curvek` | CurveK 动态选择 `k` |
| `vanilla` | 不使用投机解码（普通自回归解码） |
| `static_k_1` ... `static_k_7` | 固定 draft 深度基线 |
| `stock_ngram` | 固定宽度 n-gram 投机解码基线 |

### 3. 运行时环境变量

在已应用 `curvek_patches/vllm` 的 vLLM 环境中，可直接通过环境变量启用与配置 CurveK（详见 [`docs/CURVEK_INTERFACE.md`](docs/CURVEK_INTERFACE.md)）：

```bash
export VLLM_CURVEK_ENABLE=1
export VLLM_CURVEK_COST_RATIO=0.08
export VLLM_CURVEK_ROUNDING=floor
export VLLM_CURVEK_ALPHA=0.5
# 可选：记录每步决策轨迹；常规生产/测速场景建议不设置
# export VLLM_CURVEK_HISTORY_PATH=/path/to/curvek_history.jsonl
```

### 4. 输入格式与输出字段

输入支持 JSONL（每行一条样本）或 JSON（数组、单个对象，或包含 `questions` / `data` / `examples` 字段的对象），兼容常见字段格式：

- 对话列表：`{"conversations": [{"from": "human", "value": "..."}, ...]}`
- 直接 prompt：`{"prompt": "..."}`
- 问题字段：`{"question": "..."}`
- 指令加输入：`{"instruction": "...", "input": "..."}`
- 纯文本：`{"text": "..."}`

评测结果写入 `--output-json`，包含 `tokens_per_sec`、`decode_throughput`、`curvek_enabled`、`history_path`、可选的 `controller_summary`，以及用于跨组一致性校验的 prompt / output 哈希。

### 5. CPU 单元测试

无需 GPU 即可验证核心控制器逻辑：

```bash
pytest tests -v
```

## 引用

如果本仓库对您的研究或工程有所帮助，欢迎引用我们的论文：

```bibtex
@article{wang2026curvek,
  title   = {CurveK: Throughput-Curve Estimation for Batched Speculative Decoding},
  author  = {Wang, Guanghui and Ma, Ting and Yang, Zhiyong and Wang, Zitai and Liu, Meizhen and Li, Jinfeng and Huang, Longtao and Xue, Hui and Hong, Haiwen and Xu, Qianqian and Huang, Qingming},
  year    = {2026}
}
```

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。
