"""CPU unit tests for the CurveK draft-depth controller."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CONTROLLER_PATH = (
    Path(__file__).resolve().parents[1]
    / "curvek_patches"
    / "vllm"
    / "v1"
    / "spec_decode"
    / "curvek_controller.py"
)

_SPEC = importlib.util.spec_from_file_location("curvek_controller", CONTROLLER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["curvek_controller"] = _MOD
_SPEC.loader.exec_module(_MOD)

CurveKController = _MOD.CurveKController
_throughput_argmax = _MOD._throughput_argmax


def test_throughput_argmax_empty_or_zero_kmax() -> None:
    assert _throughput_argmax(np.array([], dtype=np.float32), k_max=7, cost_ratio=0.08) == 0.0
    assert _throughput_argmax(np.array([3.0], dtype=np.float32), k_max=0, cost_ratio=0.08) == 0.0


def test_throughput_argmax_selects_curve_peak() -> None:
    # Homogeneous accepted depth Z = 3 -> k=3 maximizes (1 + min(k, 3)) / (1 + 0.08 k).
    vals = np.array([3.0, 3.0, 3.0], dtype=np.float32)
    assert _throughput_argmax(vals, k_max=7, cost_ratio=0.08) == 3.0

    # Zero acceptance -> k=0 (disable speculation) has R(0)=1 > R(k) for all k>=1.
    zeros = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    assert _throughput_argmax(zeros, k_max=7, cost_ratio=0.08) == 0.0


def test_throughput_argmax_bimodal_batch_matches_exact_curve() -> None:
    # Half requests accept 1 token, half accept 5 tokens.
    vals = np.array([1.0, 1.0, 5.0, 5.0], dtype=np.float32)
    c_r = 0.08
    scores = [
        (1.0 + float(np.minimum(vals, k).mean())) / (1.0 + k * c_r)
        for k in range(0, 8)
    ]
    expected_k = float(int(np.argmax(scores)))
    assert _throughput_argmax(vals, k_max=7, cost_ratio=c_r) == expected_k


def test_controller_cold_start_and_ewma_update() -> None:
    ctrl = CurveKController(
        alpha=0.5,
        k_min=1,
        k_max=7,
        disable_threshold=0.5,
        probe_interval=4,
        rounding="floor",
        cost_ratio=0.08,
    )
    # Empty batch -> None
    assert ctrl.next_k([], default_k=5) is None
    # Cold start (no warm requests) -> default_k
    assert ctrl.next_k(["r1", "r2"], default_k=5) == 5

    # First observation sets state directly; second applies EWMA.
    ctrl.update({"r1": 4, "r2": 2}, k_at_step=5)
    assert ctrl.state["r1"] == pytest.approx(4.0)
    assert ctrl.state["r2"] == pytest.approx(2.0)

    ctrl.update({"r1": 2, "r2": 2}, k_at_step=5)
    assert ctrl.state["r1"] == pytest.approx(3.0)
    assert ctrl.state["r2"] == pytest.approx(2.0)


def test_controller_right_censoring_correction() -> None:
    ctrl = CurveKController(
        alpha=0.5,
        k_min=1,
        k_max=7,
        disable_threshold=0.5,
        cost_ratio=0.08,
    )
    # Observing depth == k_at_step when k_at_step < k_max applies +1 continuation correction.
    ctrl.update({"r1": 2}, k_at_step=2)
    assert ctrl.state["r1"] == pytest.approx(3.0)

    # At k_max, no +1 correction is applied.
    ctrl.update({"r2": 7}, k_at_step=7)
    assert ctrl.state["r2"] == pytest.approx(7.0)


def test_controller_disable_and_probe_interval() -> None:
    ctrl = CurveKController(
        alpha=0.5,
        k_min=1,
        k_max=7,
        disable_threshold=0.5,
        probe_interval=3,
        cost_ratio=0.08,
    )
    ctrl.update({"r1": 0, "r2": 0}, k_at_step=5)

    # First 2 steps disable drafting; 3rd step probes with k_min=1.
    assert ctrl.next_k(["r1", "r2"], default_k=5) is None
    assert ctrl.next_k(["r1", "r2"], default_k=5) is None
    assert ctrl.next_k(["r1", "r2"], default_k=5) == 1


def test_controller_evict_and_history_logging(tmp_path: Path) -> None:
    hist = tmp_path / "curvek_history.jsonl"
    ctrl = CurveKController(
        alpha=0.5,
        k_min=1,
        k_max=7,
        disable_threshold=0.5,
        cost_ratio=0.08,
        record_history=True,
        history_path=str(hist),
    )
    ctrl.update({"r1": 3, "r2": 5}, k_at_step=7)
    k = ctrl.next_k(["r1", "r2"], default_k=7)
    assert k is not None and 1 <= k <= 7

    ctrl.evict(["r1"])
    assert "r1" not in ctrl.state
    assert "r2" in ctrl.state

    ctrl.close()
    lines = [json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["k"] == k
    assert lines[0]["num_active"] == 2
    assert lines[0]["num_warm"] == 2
