#!/usr/bin/env python3
"""Measure c_r = c_d / c_t via direct forward timing on GPU.

Loads target and drafter as HF transformers models, runs N decode steps
with KV cache at batch=64, seq=256, reports mean per-step forward latency.
"""
import argparse, json, os, sys, time
import torch
from torch.cuda import Event
from transformers import AutoModelForCausalLM, AutoConfig


def measure(model, batch: int, seq_len: int, n_iters: int = 30, warmup: int = 10):
    device = model.device
    inp = torch.randint(0, 32000, (batch, seq_len), device=device)
    with torch.inference_mode():
        out = model(inp, use_cache=True)
        kv = out.past_key_values
        # warmup decode steps
        nxt = torch.randint(0, 32000, (batch, 1), device=device)
        for _ in range(warmup):
            out = model(nxt, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
        torch.cuda.synchronize()
        start = Event(enable_timing=True)
        end = Event(enable_timing=True)
        start.record()
        for _ in range(n_iters):
            out = model(nxt, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / n_iters  # ms per step


def param_gb(model, dtype_bytes=2):
    n_params = sum(p.numel() for p in model.parameters())
    return n_params * dtype_bytes / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--output", default="./results/cr_micro_bench/result.json")
    args = ap.parse_args()

    print(f"[{time.strftime('%H:%M:%S')}] loading target: {args.target}")
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.bfloat16).cuda().eval()
    target_gb = param_gb(target, 2)
    print(f"  target params = {sum(p.numel() for p in target.parameters())/1e9:.2f} B; {target_gb:.2f} GB bf16")
    c_t = measure(target, args.batch, args.seq_len, args.n_iters, args.warmup)
    print(f"  c_t = {c_t:.3f} ms/step (batch={args.batch}, seq_len={args.seq_len})")
    del target
    torch.cuda.empty_cache()

    print(f"[{time.strftime('%H:%M:%S')}] loading drafter: {args.drafter}")
    try:
        drafter = AutoModelForCausalLM.from_pretrained(args.drafter, torch_dtype=torch.bfloat16).cuda().eval()
    except Exception as e:
        # EAGLE-3 configs sometimes fail to load as standard LlamaForCausalLM.
        # Fall back: build from config.
        print(f"  from_pretrained failed ({e}), trying from_config")
        cfg = AutoConfig.from_pretrained(args.drafter)
        drafter = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).cuda().eval()
    drafter_gb = param_gb(drafter, 2)
    print(f"  drafter params = {sum(p.numel() for p in drafter.parameters())/1e9:.3f} B; {drafter_gb:.3f} GB bf16")
    c_d = measure(drafter, args.batch, args.seq_len, args.n_iters, args.warmup)
    print(f"  c_d = {c_d:.3f} ms/step (batch={args.batch}, seq_len={args.seq_len})")

    c_r = c_d / c_t
    hbm_bw_a100_80g = 1935.0  # GB/s, HBM2e 80GB
    ct_theory = target_gb / hbm_bw_a100_80g * 1000.0
    cd_theory = drafter_gb / hbm_bw_a100_80g * 1000.0
    result = {
        "target": args.target,
        "drafter": args.drafter,
        "batch": args.batch,
        "seq_len": args.seq_len,
        "c_t_ms": round(c_t, 4),
        "c_d_ms": round(c_d, 4),
        "c_r": round(c_r, 4),
        "target_params_GB": round(target_gb, 3),
        "drafter_params_GB": round(drafter_gb, 3),
        "c_t_memory_bound_theory_ms": round(ct_theory, 3),
        "c_d_memory_bound_theory_ms": round(cd_theory, 3),
        "c_r_theory": round(cd_theory / ct_theory, 4),
    }
    print("---")
    print(json.dumps(result, indent=2))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
