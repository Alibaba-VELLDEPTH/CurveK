#!/usr/bin/env python3
"""CurveK vLLM V1 benchmark.

Overrides the stock vLLM Python files with the CurveK patch overlay
code BEFORE importing vllm, starts a vLLM V1 engine with the requested
speculative drafter, runs a real-serving-scale workload, and emits
tokens/sec plus controller diagnostics.

Design choices for "representative benchmark":
- Data source: ShareGPT (real chat traces) by default; SpecBench-Mix
  retained for categorical ablations.
- sample_size ~ 1024 (enough to distinguish 5-10% speedup).
- max_num_seqs = 128 (surface straggler tail effects).
- max_tokens = 1024 with natural EOS (avoid the length-clamp artefact
  that hid CurveK's advantage in the first smoke).
- Optional CurveK history logs per-step chosen-k / disable rate via
  VLLM_CURVEK_HISTORY_PATH when --history-path is provided.

Modes (via --mode):
  curvek     -> VLLM_CURVEK_ENABLE=1, num_spec_tokens = --num-spec-tokens
  stock_ngram    -> VLLM_CURVEK_ENABLE=0, same num_spec_tokens (baseline)
  static_k_N     -> VLLM_CURVEK_ENABLE=0, num_spec_tokens = N (baseline sweep)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import site
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


CURVEK_PATCHED_FILES: tuple[str, ...] = (
    "envs.py",
    "model_executor/models/qwen3_moe.py",
    "v1/core/sched/output.py",
    "v1/core/sched/scheduler.py",
    "v1/spec_decode/curvek_controller.py",
    "v1/spec_decode/eagle.py",
    "v1/spec_decode/ngram_proposer.py",
    "v1/worker/gpu_model_runner.py",
)


SPECBENCH_CATEGORY_FILES: dict[str, str] = {
    "coding": "HumanEval.jsonl",
    "math_reasoning": "math_reasoning.jsonl",
    "qa": "qa.jsonl",
    "mt_bench": "question.jsonl",
    "rag": "rag.jsonl",
    "summarization": "summarization.jsonl",
    "translation": "translation.jsonl",
    "writing": "writing.jsonl",
}

# EAGLE-3 paper main-table datasets (arxiv 2503.01840 §5.1). Paths are
# relative to the dataset root directory passed via --data-path.
EAGLE3_PAPER_DATASETS: dict[str, str] = {
    "mt_bench": "mt_bench/question.jsonl",
    "humaneval": "humaneval/humaneval_test.json",
    "gsm8k": "gsm8k/gsm8k_test.json",
    "alpaca": "alpaca/alpaca_train.json",
    "cnn_dailymail": "cnn_dailymail/cnn_dm_test.json",
    "longbench_gov_report": "longbench/gov_report.json",
    # SWE-bench Verified: HF Arrow directory (load_from_disk), not a
    # per-file JSON. Loader dispatches to load_swebench_verified_prompts,
    # bypassing the _EAGLE3_DATASET_EXTRACTORS path.
    "swebench_verified": "swebench_verified",
}


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True, write_through=True)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def locate_vllm_install_root() -> Path:
    candidates = list(site.getsitepackages())
    user_site = site.getusersitepackages()
    if user_site:
        candidates.append(user_site)
    for p in candidates:
        root = Path(p) / "vllm"
        if (root / "__init__.py").exists():
            return root
    raise RuntimeError(
        "vllm package not found in any site-packages; image must provide "
        "stock vllm before benchmark can patch it.")


def override_vllm(patches_dir: Path, vllm_root: Path) -> dict:
    summary: dict = {"patches_dir": str(patches_dir),
                     "vllm_root": str(vllm_root),
                     "patched_files": []}
    for rel in CURVEK_PATCHED_FILES:
        src = patches_dir / rel
        dst = vllm_root / rel
        if not src.exists():
            raise FileNotFoundError(f"missing patch source: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        summary["patched_files"].append(rel)
    return summary


def iter_json_items(path: Path):
    """Yield records from a JSON or JSONL file, regardless of extension.

    The EAGLE-3 paper datasets (gsm8k, humaneval, cnn_dm, ...) are shipped
    as JSONL with a .json suffix, so we cannot rely on the extension.
    Strategy: try whole-file json.load first; on "Extra data" fall back to
    line-by-line JSONL parsing.
    """
    with path.open("r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as err:
            if "Extra data" not in str(err):
                raise
            handle.seek(0)
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
            return
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            for key in ("questions", "data", "examples"):
                value = data.get(key)
                if isinstance(value, list):
                    yield from value
                    return
            yield data


def _extract_prompt_text(item) -> str:
    if not isinstance(item, dict):
        return ""
    instr = item.get("instruction")
    inp = item.get("input")
    if isinstance(instr, str) and instr.strip():
        text = instr.strip()
        if isinstance(inp, str) and inp.strip():
            text = f"{text}\n\n{inp.strip()}"
        return text
    for key in ("prompt", "question", "input", "text"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value and isinstance(value[0], str):
            return value[0].strip()
    return ""


def _extract_sharegpt_first_human(item) -> str:
    """Extract the first human turn from a ShareGPT conversation record."""
    if not isinstance(item, dict):
        return ""
    conversations = item.get("conversations")
    if not isinstance(conversations, list):
        return ""
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from", "")).lower()
        if role in ("human", "user"):
            value = turn.get("value")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def load_specbench_prompts(data_root: Path, per_category: int) -> list[dict]:
    records: list[dict] = []
    for category, filename in SPECBENCH_CATEGORY_FILES.items():
        path = data_root / filename
        if not path.exists():
            raise FileNotFoundError(f"missing SpecBench file: {path}")
        taken = 0
        for source_index, item in enumerate(iter_json_items(path)):
            text = _extract_prompt_text(item)
            if not text:
                continue
            records.append({
                "category": category,
                "source_index": source_index,
                "text": text,
            })
            taken += 1
            if taken >= per_category:
                break
        if taken < per_category:
            log(f"warning: only {taken}/{per_category} prompts for {category}")
    return records


def _extract_cnn_dailymail(item) -> str:
    """CNN/DM items: summarize the article ('article' field)."""
    if not isinstance(item, dict):
        return ""
    article = item.get("article") or item.get("prompt") or item.get("input")
    if isinstance(article, list) and article:
        article = article[0]
    if not isinstance(article, str):
        return ""
    return f"Summarize the following article briefly:\n\n{article.strip()}"


def _extract_gsm8k(item) -> str:
    if not isinstance(item, dict):
        return ""
    q = item.get("question") or item.get("prompt") or item.get("input")
    if isinstance(q, str) and q.strip():
        return q.strip()
    return ""


def _extract_humaneval(item) -> str:
    if not isinstance(item, dict):
        return ""
    prompt = item.get("prompt") or item.get("input") or item.get("question")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    return ""


def _extract_alpaca(item) -> str:
    if not isinstance(item, dict):
        return ""
    instr = item.get("instruction") or item.get("prompt")
    inp = item.get("input")
    if isinstance(instr, str) and instr.strip():
        text = instr.strip()
        if isinstance(inp, str) and inp.strip():
            text = f"{text}\n\n{inp.strip()}"
        return text
    return ""


def _extract_mt_bench(item) -> str:
    if not isinstance(item, dict):
        return ""
    for key in ("prompt", "question", "turns"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value and isinstance(value[0], str):
            return value[0].strip()
    return ""


_EAGLE3_DATASET_EXTRACTORS = {
    "mt_bench": _extract_mt_bench,
    "humaneval": _extract_humaneval,
    "gsm8k": _extract_gsm8k,
    "alpaca": _extract_alpaca,
    "cnn_dailymail": _extract_cnn_dailymail,
    "longbench_gov_report": lambda item: "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n" + (item.get("context") or "") + "\n\nNow, write a one-page summary of the report.\n\nSummary:",
}


def load_eagle3_paper_prompts(data_root: Path, dataset: str,
                              num_samples: int,
                              min_prompt_tokens: int,
                              max_prompt_tokens: int,
                              tokenizer, seed: int) -> list[dict]:
    """Load prompts from one of the EAGLE-3 paper benchmarks.

    ``data_root`` is the folder containing per-dataset subdirs
    (e.g. ``./datasets/eagle3_benchmarks/``).
    ``dataset`` in {mt_bench, humaneval, gsm8k, alpaca, cnn_dailymail,
    longbench_gov_report}.
    """
    if dataset not in EAGLE3_PAPER_DATASETS:
        raise ValueError(f"unsupported EAGLE-3 dataset: {dataset}")
    rel = EAGLE3_PAPER_DATASETS[dataset]
    data_path = data_root / rel
    if not data_path.exists():
        raise FileNotFoundError(f"missing EAGLE-3 dataset file: {data_path}")
    extractor = _EAGLE3_DATASET_EXTRACTORS[dataset]
    records: list[dict] = []
    too_short = too_long = empty = 0
    log(f"Loading EAGLE-3 paper dataset {dataset} from {data_path}")
    for source_index, item in enumerate(iter_json_items(data_path)):
        text = extractor(item)
        if not text:
            empty += 1
            continue
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True)
        plen = len(prompt_ids)
        if plen < min_prompt_tokens:
            too_short += 1
            continue
        if plen > max_prompt_tokens:
            too_long += 1
            continue
        records.append({
            "category": dataset,
            "source_index": source_index,
            "text": text,
            "prompt_len": plen,
        })
    log(f"{dataset}: kept={len(records)} empty={empty} "
        f"short<{min_prompt_tokens}={too_short} "
        f"long>{max_prompt_tokens}={too_long}")
    rng = random.Random(seed)
    rng.shuffle(records)
    subset = records[:num_samples]
    if len(subset) < num_samples:
        log(f"warning: only {len(subset)}/{num_samples} {dataset} prompts "
            f"passed filter")
    return subset


def load_swebench_verified_prompts(data_path: Path, num_samples: int,
                                   tokenizer, seed: int,
                                   min_prompt_tokens: int,
                                   max_prompt_tokens: int,
                                   include_hints: bool = True,
                                   include_patches: bool = True) -> list[dict]:
    """Load SWE-bench Verified prompts from a HuggingFace Arrow directory.

    Raw problem_statement text is short for long-context SD (p50 ~300 tok,
    p90 ~800 tok). We concatenate problem_statement + hints_text + patch +
    test_patch so the model receives the full repo-issue context (p50 lifts
    to ~2-3K tok). The trailing instruction asks for a minimal code fix.

    Args:
        data_path: directory saved by ``datasets.save_to_disk``.
        num_samples: final count after filtering and shuffling.
        tokenizer: used for length filter via chat template.
        seed: deterministic shuffle.
        min_prompt_tokens / max_prompt_tokens: filter window (post chat
            template).
        include_hints: append maintainer ``hints_text`` if available.
        include_patches: append reference ``patch`` and ``test_patch`` for
            repo context (recommended for long-context SD benchmarking).

    Returns list of ``{category, source_index, text, prompt_len, repo,
    instance_id}``. ``category`` uses the ``difficulty`` column so
    downstream per-category logging mirrors SpecBench / LongBench.
    """
    try:
        from datasets import load_from_disk
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "SWE-bench Verified requires the `datasets` library "
            "(pip install datasets)") from exc

    if not data_path.exists():
        raise FileNotFoundError(
            f"SWE-bench Verified source missing: {data_path}")
    log(f"Loading SWE-bench Verified from {data_path}")
    ds = load_from_disk(str(data_path))

    records: list[dict] = []
    too_short = too_long = empty = 0
    for source_index, row in enumerate(ds):
        problem = (row.get("problem_statement") or "").strip()
        if not problem:
            empty += 1
            continue
        repo = (row.get("repo") or "").strip()
        parts = [f"Repository: {repo}", f"Issue:\n{problem}"]
        if include_hints:
            hints = (row.get("hints_text") or "").strip()
            if hints:
                parts.append(f"Maintainer hints:\n{hints}")
        if include_patches:
            patch = (row.get("patch") or "").strip()
            test_patch = (row.get("test_patch") or "").strip()
            if patch:
                parts.append(f"Reference patch (for context):\n{patch}")
            if test_patch:
                parts.append(f"Test patch:\n{test_patch}")
        parts.append(
            "Write a minimal code fix for the above issue, targeting "
            "the files shown in the patches.")
        text = "\n\n".join(parts)

        # Token filter via chat template to stay consistent with the
        # EAGLE-3 loader; the main() path later re-applies the template
        # for prompt_texts.
        try:
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=True)
        except Exception:
            # Fallback when the tokenizer has no chat_template registered
            # (e.g. early Qwen3-Coder checkpoint). Use raw encode as a
            # conservative proxy for prompt length.
            prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        plen = len(prompt_ids)
        if plen < min_prompt_tokens:
            too_short += 1
            continue
        if plen > max_prompt_tokens:
            too_long += 1
            continue
        records.append({
            "category": row.get("difficulty") or "unknown",
            "source_index": source_index,
            "text": text,
            "prompt_len": plen,
            "repo": repo,
            "instance_id": row.get("instance_id") or "",
        })
    log(f"swebench_verified: kept={len(records)} empty={empty} "
        f"short<{min_prompt_tokens}={too_short} "
        f"long>{max_prompt_tokens}={too_long}")
    rng = random.Random(seed)
    rng.shuffle(records)
    subset = records[:num_samples]
    if len(subset) < num_samples:
        log(f"warning: only {len(subset)}/{num_samples} swebench_verified "
            f"prompts passed filter; consider widening token limits or "
            f"toggling include_hints/include_patches")
    return subset


def load_sharegpt_prompts(data_path: Path, num_samples: int,
                          min_prompt_tokens: int, max_prompt_tokens: int,
                          tokenizer, seed: int) -> list[dict]:
    """Read prompt records, filter by prompt token length, shuffle
    deterministically, return ``num_samples`` records.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"prompt source missing: {data_path}")
    log(f"Loading prompts from {data_path}")
    records: list[dict] = []
    total_scanned = 0
    too_short = 0
    too_long = 0
    oversample_cap = max(num_samples * 6, num_samples + 2000)
    for source_index, item in enumerate(iter_json_items(data_path)):
        total_scanned += 1
        text = _extract_sharegpt_first_human(item) or _extract_prompt_text(item)
        if not text:
            continue
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True)
        plen = len(prompt_ids)
        if plen < min_prompt_tokens:
            too_short += 1
            continue
        if plen > max_prompt_tokens:
            too_long += 1
            continue
        records.append({
            "category": "prompt",
            "source_index": source_index,
            "text": text,
            "prompt_len": plen,
        })
        if len(records) >= oversample_cap:
            break
    log(f"Prompts scanned={total_scanned} kept={len(records)} "
        f"(short<{min_prompt_tokens}={too_short}, long>{max_prompt_tokens}={too_long})")
    rng = random.Random(seed)
    rng.shuffle(records)
    subset = records[:num_samples]
    if len(subset) < num_samples:
        log(f"warning: only {len(subset)}/{num_samples} prompts "
            f"passed filter; consider widening token limits")
    return subset


def load_lmsys_chat_1m_prompts(data_path: Path, num_samples: int,
                               seed: int) -> list[dict]:
    """Read a pre-filtered LMSYS-Chat-1M manifest (jsonl) and return
    ``num_samples`` records. The manifest is pre-filtered offline with
    language=='English' and token-length 16-2048; this loader does no
    further filtering so runs are reproducible from the manifest alone.

    Each jsonl line must have keys: conversation_id, model, language,
    text, prompt_len.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"LMSYS manifest missing: {data_path}")
    log(f"Loading LMSYS-Chat-1M manifest from {data_path}")
    records: list[dict] = []
    with data_path.open("r", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            records.append({
                "category": "lmsys_chat_1m",
                "source_index": source_index,
                "text": text,
                "conversation_id": item.get("conversation_id"),
                "model": item.get("model"),
                "language": item.get("language", "English"),
                "prompt_len": item.get("prompt_len"),
            })
            if len(records) >= num_samples:
                break
    if len(records) < num_samples:
        raise RuntimeError(
            f"LMSYS manifest yielded {len(records)} < {num_samples} "
            f"prompts; regenerate manifest with larger sample or lower target")
    log(f"LMSYS loaded {len(records)} prompts from manifest (pre-shuffled)")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CurveK vLLM V1 benchmark")
    parser.add_argument("--model", required=True)
    parser.add_argument("--patches-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--data-source",
        choices=[
            "sharegpt", "specbench_mix", "mt_bench", "humaneval", "gsm8k",
            "alpaca", "cnn_dailymail", "longbench_gov_report",
            "swebench_verified", "lmsys_chat_1m",
        ],
        default="sharegpt",
        help="sharegpt: real chat traces; specbench_mix: 8-category mix; "
        "mt_bench/humaneval/gsm8k/alpaca/cnn_dailymail: EAGLE-3 paper "
        "per-dataset benchmark (arxiv 2503.01840 §5.1); "
        "swebench_verified: 500 verified SWE-bench tasks (issue + patch "
        "context) for code speculative decoding long-context evaluation.")
    parser.add_argument("--data-path", default=None,
                        help="file (sharegpt jsonl) or dir (specbench_mix)")
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--per-category", type=int, default=128,
                        help="specbench_mix only")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--num-spec-tokens", type=int, default=7)
    parser.add_argument("--drafter",
                        choices=["ngram", "eagle", "eagle3", "none"],
                        default="ngram",
                        help="speculative decoding drafter type. "
                        "'none' means vanilla decoding without speculation "
                        "(baseline for speedup calculations).")
    parser.add_argument("--eagle-model-path", default=None,
                        help="EAGLE / EAGLE3 draft model path (required "
                        "when --drafter in {eagle, eagle3})")
    parser.add_argument("--speculative-token-tree", default=None,
                        help="tree structure string for EAGLE tree "
                        "verification, e.g. '[(0,), (0,0), (0,1), "
                        "(0,0,0), (0,0,1), (0,1,0)]'. When None the "
                        "drafter runs in linear-chain mode.")
    parser.add_argument("--prompt-lookup-max", type=int, default=3)
    parser.add_argument("--prompt-lookup-min", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--min-prompt-tokens", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.85)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature. 0.0 = greedy (default, reproducible). "
                        "T>0 enables stochastic sampling; vary --seed across runs "
                        "for noise averaging.")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--force-enforce-eager", action="store_true",
                        help="Diagnostic: force enforce_eager=True (same as env FORCE_ENFORCE_EAGER=1).")
    parser.add_argument("--disable-prefix-cache", action="store_true",
                        help="Diagnostic: disable prefix caching (same as env DISABLE_PREFIX_CACHE=1).")
    parser.add_argument("--cuda-launch-blocking", action="store_true",
                        help="set CUDA_LAUNCH_BLOCKING=1 env for debug stacks")
    parser.add_argument("--enable-log-stats", action="store_true",
                        help="Diagnostic: enable vLLM log stats (same as env ENABLE_LOG_STATS=1).")
    parser.add_argument("--trust-remote-code", action="store_true",
                        default=True,
                        help="Pass trust_remote_code=True to LLM. "
                        "EAGLE/EAGLE3 draft models published on HF often "
                        "ship custom modeling code.")
    parser.add_argument("--warmup-prompts", type=int, default=16)
    parser.add_argument(
        "--warmup-mode",
        choices=["held_out", "legacy", "off"],
        default="held_out",
        help="held_out (default): disjoint tail warmup, head timing (zero "
        "prefix-cache pollution). legacy: pre-2026-04-22 behavior "
        "(prompt_texts[:N] warmup, full prompt_texts timing; prefix-cache "
        "warms head of timing set; use when comparing against existing data "
        "collected with the old warmup for apples-to-apples relative gain). "
        "off: skip warmup entirely (first-batch cold-start penalty).")
    parser.add_argument("--mode",
                        choices=[
                            "curvek", "stock_ngram", "vanilla",
                            "static_k_1", "static_k_2", "static_k_3", "static_k_4",
                            "static_k_5", "static_k_6", "static_k_7"
                        ],
                        default="curvek",
                        help="mode tag used for output naming; engine "
                        "behaviour is driven by --num-spec-tokens + env. "
                        "'vanilla' means no speculative decoding (uses "
                        "--drafter none implicitly).")
    parser.add_argument("--disable-curvek", action="store_true",
                        help="force VLLM_CURVEK_ENABLE=0 regardless "
                        "of --mode")
    parser.add_argument("--history-path", default=None,
                        help="optional VLLM_CURVEK_HISTORY_PATH; unset by "
                        "default to avoid per-step JSONL write overhead")
    parser.add_argument("--curvek-rounding",
                        choices=["floor", "round", "ceil"],
                        default="floor")
    parser.add_argument(
        "--curvek-cost-ratio",
        type=float,
        default=0.08,
        help="Drafter / target single-forward cost ratio (c_d / c_t). "
        "Default 0.08.")
    return parser.parse_args()


def summarise_history(path: Path) -> dict:
    """Read controller history jsonl and summarise k distribution."""
    if not path.exists():
        return {"available": False}
    k_counter: Counter = Counter()
    disable_count = 0
    records = 0
    target_value_samples: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records += 1
            k = rec.get("k")
            if k is None:
                disable_count += 1
            else:
                k_counter[int(k)] += 1
            tv = rec.get("target_value")
            if isinstance(tv, (int, float)):
                target_value_samples.append(float(tv))
    total = records or 1
    summary = {
        "available": True,
        "steps_recorded": records,
        "disable_rate": disable_count / total,
        "k_distribution": dict(sorted(k_counter.items())),
        "target_value_mean": (sum(target_value_samples) / len(target_value_samples)
                              if target_value_samples else None),
        "target_value_samples": len(target_value_samples),
    }
    return summary


def wait_for_history_quiesce(path: Path,
                             polls: int = 20,
                             sleep_s: float = 0.5,
                             stable_polls: int = 3) -> None:
    """Wait until the controller history file exists and stops growing.

    This avoids summarising too early while async engine-side writes are still
    landing on remote-visible storage.
    """
    last_size = None
    stable = 0
    for _ in range(polls):
        size = path.stat().st_size if path.exists() else None
        if size is not None and size == last_size and size > 0:
            stable += 1
            if stable >= stable_polls:
                return
        else:
            stable = 0
            last_size = size
        time.sleep(sleep_s)


def main() -> None:
    configure_stdio()
    args = parse_args()

    # Derive effective env from --mode + --disable-curvek.
    mode_tag = args.mode
    if args.disable_curvek or mode_tag != "curvek":
        os.environ["VLLM_CURVEK_ENABLE"] = "0"
        curvek_enabled = False
    else:
        os.environ["VLLM_CURVEK_ENABLE"] = "1"
        curvek_enabled = True
    os.environ["VLLM_CURVEK_ROUNDING"] = args.curvek_rounding
    os.environ["VLLM_CURVEK_COST_RATIO"] = str(args.curvek_cost_ratio)
    log(f"Mode: {mode_tag} (VLLM_CURVEK_ENABLE="
        f"{os.environ['VLLM_CURVEK_ENABLE']}, "
        f"rounding={args.curvek_rounding}, "
        f"cost_ratio={args.curvek_cost_ratio})")

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if curvek_enabled and args.history_path:
        history_path = Path(args.history_path)
        # Fresh file each run so the summariser reads only this arm.
        if history_path.exists():
            history_path.unlink()
        os.environ["VLLM_CURVEK_HISTORY_PATH"] = str(history_path)
        log(f"CurveK controller history -> {history_path}")
    else:
        history_path = None
        os.environ.pop("VLLM_CURVEK_HISTORY_PATH", None)

    patches_dir = Path(args.patches_dir).resolve()
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"patches dir missing: {patches_dir}")

    vllm_root = locate_vllm_install_root()
    override_summary = override_vllm(patches_dir, vllm_root)
    log(f"Overrode {len(override_summary['patched_files'])} vllm files "
        f"at {vllm_root}")

    # Import vllm after override (expects stock 0.11.0 from image).
    import vllm  # noqa: E402
    from vllm import LLM, SamplingParams  # noqa: E402
    from transformers import AutoTokenizer  # noqa: E402
    log(f"vllm version: {getattr(vllm, '__version__', 'unknown')}")

    log(f"Loading tokenizer from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model,
                                              trust_remote_code=False)

    if not args.data_path:
        raise ValueError(
            f"--data-path is required for --data-source={args.data_source}")
    data_path = Path(args.data_path)

    if args.data_source == "sharegpt":
        prompts = load_sharegpt_prompts(
            data_path=data_path,
            num_samples=args.num_samples,
            min_prompt_tokens=args.min_prompt_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
            tokenizer=tokenizer,
            seed=args.seed,
        )
    elif args.data_source == "specbench_mix":
        prompts = load_specbench_prompts(data_path, args.per_category)
        # Shuffle so each vLLM FIFO batch mixes prompts across 8 categories
        # (otherwise continuous batching groups same-category prompts together,
        # defeating heterogeneous-batch evaluation).
        import random as _shuffle_rng
        _shuffle_rng.Random(args.seed).shuffle(prompts)
    elif args.data_source == "lmsys_chat_1m":
        prompts = load_lmsys_chat_1m_prompts(
            data_path=data_path,
            num_samples=args.num_samples,
            seed=args.seed,
        )
    elif args.data_source == "swebench_verified":
        prompts = load_swebench_verified_prompts(
            data_path=data_path,
            num_samples=args.num_samples,
            tokenizer=tokenizer,
            seed=args.seed,
            min_prompt_tokens=args.min_prompt_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
        )
    else:  # mt_bench / humaneval / gsm8k / alpaca / cnn_dailymail / longbench_gov_report
        prompts = load_eagle3_paper_prompts(
            data_root=data_path,
            dataset=args.data_source,
            num_samples=args.num_samples,
            min_prompt_tokens=args.min_prompt_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
            tokenizer=tokenizer,
            seed=args.seed,
        )

    if not prompts:
        raise RuntimeError("no prompts loaded")

    # Apply chat template for both data sources; stock engine doesn't do
    # this automatically.
    prompt_texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": rec["text"]}],
            add_generation_prompt=True,
            tokenize=False)
        for rec in prompts
    ]
    log(f"Loaded {len(prompt_texts)} prompts from {args.data_source}")

    if args.drafter == "none" or mode_tag == "vanilla":
        speculative_config = None
        log("Vanilla decoding: speculative_config disabled")
    elif args.drafter == "ngram":
        speculative_config = {
            "method": "ngram",
            "num_speculative_tokens": args.num_spec_tokens,
            "prompt_lookup_max": args.prompt_lookup_max,
            "prompt_lookup_min": args.prompt_lookup_min,
        }
    else:  # eagle / eagle3
        if not args.eagle_model_path:
            raise ValueError("--eagle-model-path is required for EAGLE drafters")
        speculative_config = {
            "method": args.drafter,
            "model": args.eagle_model_path,
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if args.speculative_token_tree:
            speculative_config["speculative_token_tree"] = \
                args.speculative_token_tree
    log(f"Speculative config: {speculative_config}")

    # Diagnostic overrides: CLI flag takes precedence, env var is local-debug fallback.
    force_enforce_eager = args.force_enforce_eager or os.environ.get("FORCE_ENFORCE_EAGER", "0") == "1"
    disable_prefix_cache = args.disable_prefix_cache or os.environ.get("DISABLE_PREFIX_CACHE", "0") == "1"
    enable_log_stats_override = args.enable_log_stats or os.environ.get("ENABLE_LOG_STATS", "0") == "1"
    log(
        f"Diagnostic resolved: force_enforce_eager={force_enforce_eager} "
        f"disable_prefix_cache={disable_prefix_cache} "
        f"enable_log_stats={enable_log_stats_override}")

    llm_kwargs = dict(
        model=args.model,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager or force_enforce_eager,
        enable_prefix_caching=not disable_prefix_cache,
        disable_log_stats=not enable_log_stats_override,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
    )
    if speculative_config is not None:
        llm_kwargs["speculative_config"] = speculative_config
    log("Building LLM "
        f"num_spec_tokens={args.num_spec_tokens} max_num_seqs={args.max_num_seqs}")
    t_build_start = time.time()
    llm = LLM(**llm_kwargs)
    t_build = time.time() - t_build_start
    log(f"LLM ready in {t_build:.1f}s")

    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    # Warmup: mode chosen via --warmup-mode.
    #   held_out (default, clean): disjoint tail warmup, head timing.
    #   legacy: pre-2026-04-22 overlapping warmup (needed for apples-to-apples
    #     comparison with existing data collected under the old warmup).
    #   off: skip warmup; first batch pays cold-start.
    warmup_n = min(args.warmup_prompts, len(prompt_texts))
    if args.warmup_mode == "legacy" and warmup_n > 0:
        log(f"Warmup run ({warmup_n} legacy overlapping prompts)")
        _ = llm.generate(prompt_texts[:warmup_n], sampling, use_tqdm=False)
    elif args.warmup_mode == "held_out" and 0 < warmup_n < len(prompt_texts):
        warmup_texts = prompt_texts[-warmup_n:]
        prompt_texts = prompt_texts[:-warmup_n]
        log(f"Warmup run ({warmup_n} held-out prompts); "
            f"timing on disjoint {len(prompt_texts)} prompts")
        _ = llm.generate(warmup_texts, sampling, use_tqdm=False)
    elif args.warmup_mode == "held_out" and warmup_n > 0:
        log(f"Warmup skipped: warmup_n={warmup_n} >= total {len(prompt_texts)}")
    elif args.warmup_mode == "off":
        log("Warmup skipped (--warmup-mode=off)")

    log(f"Timed generation on {len(prompt_texts)} prompts "
        f"(warmup_mode={args.warmup_mode}; see num_prompts in result JSON)")
    t0 = time.time()
    outputs = llm.generate(prompt_texts, sampling, use_tqdm=False)
    dt = time.time() - t0
    log(f"Generation finished in {dt:.2f}s")

    total_gen = sum(len(o.outputs[0].token_ids) for o in outputs)
    tokens_per_sec = total_gen / dt if dt > 0 else 0.0

    # Prefill / decode time split from RequestOutput.metrics
    arrival_times = []
    first_token_times = []
    finished_times = []
    for o in outputs:
        m = getattr(o, "metrics", None)
        if m is None:
            continue
        if getattr(m, "arrival_time", None) is not None:
            arrival_times.append(m.arrival_time)
        if getattr(m, "first_token_time", None) is not None:
            first_token_times.append(m.first_token_time)
        if getattr(m, "finished_time", None) is not None:
            finished_times.append(m.finished_time)
    if arrival_times and first_token_times and finished_times:
        batch_start = min(arrival_times)
        batch_prefill_end = max(first_token_times)
        batch_end = max(finished_times)
        prefill_time_sec = max(0.0, batch_prefill_end - batch_start)
        decode_time_sec = max(0.0, batch_end - batch_prefill_end)
    else:
        prefill_time_sec = 0.0
        decode_time_sec = dt
    decode_throughput = (total_gen / decode_time_sec
                         if decode_time_sec > 0 else 0.0)
    log(f"Prefill: {prefill_time_sec:.2f}s | Decode: {decode_time_sec:.2f}s "
        f"| decode_throughput: {decode_throughput:.2f} tok/s")


    per_category: dict[str, dict] = {}
    per_request_lengths: list[int] = []
    for record, out in zip(prompts, outputs):
        cat = record["category"]
        gen_len = len(out.outputs[0].token_ids)
        per_request_lengths.append(gen_len)
        bucket = per_category.setdefault(
            cat, {"num_requests": 0, "total_tokens": 0})
        bucket["num_requests"] += 1
        bucket["total_tokens"] += gen_len

    per_category_stats = {
        cat: {
            "num_requests": stats["num_requests"],
            "total_tokens": stats["total_tokens"],
            "avg_tokens_per_request": (
                stats["total_tokens"] / stats["num_requests"]
                if stats["num_requests"] > 0 else 0.0),
        }
        for cat, stats in per_category.items()
    }

    # Per-sample hash sidecar (jsonl beside main output_json): prompt_sha256
    # + output_sha256 + source identity per timing sample. Enables cross-arm
    # verification that 3 arms ran identical prompts (temperature=0 greedy
    # should match token-for-token).
    import hashlib
    sample_records: list[dict] = []
    for i, (record, out) in enumerate(zip(prompts, outputs)):
        prompt_txt = prompt_texts[i] if i < len(prompt_texts) else ""
        gen_txt = out.outputs[0].text or ""
        sample_records.append({
            "idx": i,
            "category": record.get("category"),
            "conversation_id": record.get("conversation_id"),
            "source_model": record.get("model"),
            "language": record.get("language"),
            "prompt_len": record.get("prompt_len"),
            "output_tokens": len(out.outputs[0].token_ids),
            "prompt_sha256": hashlib.sha256(
                prompt_txt.encode("utf-8")).hexdigest(),
            "output_sha256": hashlib.sha256(
                gen_txt.encode("utf-8")).hexdigest(),
        })
    sidecar_path = output_path.with_suffix(".samples.jsonl")
    with sidecar_path.open("w", encoding="utf-8") as handle:
        for s in sample_records:
            handle.write(json.dumps(s, ensure_ascii=False) + "\n")
    log(f"Wrote sample sidecar to {sidecar_path} ({len(sample_records)} entries)")

    # Length percentiles for straggler insight.
    import statistics
    sorted_lens = sorted(per_request_lengths)

    def _pct(arr, p):
        if not arr:
            return 0.0
        idx = max(0, min(len(arr) - 1, int(round((p / 100) * (len(arr) - 1)))))
        return arr[idx]

    length_stats = {
        "mean": statistics.mean(sorted_lens) if sorted_lens else 0.0,
        "median": statistics.median(sorted_lens) if sorted_lens else 0.0,
        "p10": _pct(sorted_lens, 10),
        "p50": _pct(sorted_lens, 50),
        "p90": _pct(sorted_lens, 90),
        "p99": _pct(sorted_lens, 99),
        "max": sorted_lens[-1] if sorted_lens else 0,
        "min": sorted_lens[0] if sorted_lens else 0,
    }

    if history_path is not None:
        wait_for_history_quiesce(history_path)

    controller_summary = (summarise_history(history_path)
                          if history_path is not None else {
                              "available": False
                          })

    result = {
        "mode": mode_tag,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "patched_files": override_summary["patched_files"],
        "patches_dir": override_summary["patches_dir"],
        "vllm_root": override_summary["vllm_root"],
        "data_source": args.data_source,
        "data_path": str(data_path),
        "num_prompts": len(prompt_texts),
        "build_time_sec": round(t_build, 3),
        "elapsed_sec": round(dt, 3),
        "total_generated_tokens": total_gen,
        "tokens_per_sec": round(tokens_per_sec, 2),
        "prefill_time_sec": round(prefill_time_sec, 3),
        "decode_time_sec": round(decode_time_sec, 3),
        "decode_throughput": round(decode_throughput, 2),
        "generated_length_stats": length_stats,
        "model": args.model,
        "speculative_config": (
            {
                k: v
                for k, v in speculative_config.items()
                if isinstance(v, (str, int, float, bool, type(None)))
            }
            if speculative_config is not None
            else None
        ),
        "max_num_seqs": args.max_num_seqs,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "temperature": args.temperature,
        "warmup_mode": args.warmup_mode,
        "warmup_prompts": args.warmup_prompts,
        "curvek_enabled": curvek_enabled,
        "per_category": per_category_stats,
        "sample_sidecar_path": str(sidecar_path),
        "sample_count": len(sample_records),
        "history_path": str(history_path) if history_path is not None else None,
        "controller_summary": controller_summary,
    }

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    log(f"Wrote result to {output_path}: {tokens_per_sec:.2f} tok/s "
        f"({total_gen} tokens / {dt:.2f}s)")


if __name__ == "__main__":
    main()
