# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, TextIO

import numpy as np


def _throughput_argmax(values: np.ndarray, k_max: int, cost_ratio: float) -> float:
    """Return argmax_k R(k) for the CurveK throughput objective.

    R(k) = (1 + mean_i min(k, Z_i)) / (1 + k * c_r), with k=0 as the
    vanilla decoding fallback. The controller disables speculation when
    k=0 is optimal.
    """
    k_max = int(k_max)
    if k_max <= 0 or values.size == 0:
        return 0.0

    # Compute all candidate accepted depths in one tiny vectorized pass.
    # This preserves the original float32 NumPy reduction semantics while
    # avoiding one NumPy dispatch per candidate k on every scheduler step.
    ks = np.arange(1, k_max + 1, dtype=values.dtype)
    accepted_by_k = np.minimum(values[:, None], ks[None, :]).mean(axis=0)

    best_k, best_score = 0, 1.0
    for k, accepted in enumerate(accepted_by_k, start=1):
        score = (float(accepted) + 1.0) / (1.0 + k * cost_ratio)
        if score > best_score:
            best_score = score
            best_k = k
    return float(best_k)


@dataclass
class CurveKController:
    """Batch-uniform CurveK draft-depth controller.

    The controller keeps a per-request EWMA of accepted draft depth Z_i,
    then emits one batch-level k by maximizing the CurveK throughput
    objective over k in [0, k_max]. A returned ``None`` disables drafting for
    the next step.

    Observed accepted depth is censored by the k used to generate the draft.
    When an observation hits that ceiling and the ceiling is below k_max, the
    update uses k_at_step + 1 as a conservative lower-bound correction so the
    state can recover from low-k saturation.
    """

    alpha: float
    k_min: int
    k_max: int
    disable_threshold: float
    probe_interval: int = 10
    rounding: str = "floor"
    cost_ratio: float = 0.08
    record_history: bool = False
    history_path: Optional[str] = None
    state: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list, repr=False)
    _disabled_streak: int = 0
    _step_counter: int = 0
    _history_file: Optional[TextIO] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.history_path is None:
            env_path = os.getenv("VLLM_CURVEK_HISTORY_PATH")
            if env_path:
                self.history_path = env_path
        if self.history_path:
            os.makedirs(os.path.dirname(self.history_path) or ".",
                        exist_ok=True)
            self._history_file = open(self.history_path, "a", buffering=1)

    def update(self,
               accepted_depths: dict[str, int],
               k_at_step: Optional[int] = None) -> None:
        """Update per-request EWMA from observed accepted draft depths."""
        upper_saturation = (k_at_step is not None
                            and 0 < k_at_step < self.k_max)
        for req_id, depth in accepted_depths.items():
            value = float(depth)
            if upper_saturation and depth >= k_at_step:
                value = float(k_at_step + 1)
            old = self.state.get(req_id)
            self.state[req_id] = value if old is None else (
                self.alpha * value + (1.0 - self.alpha) * old)

    def evict(self, request_ids: Iterable[str]) -> None:
        """Remove EWMA state for finished or aborted requests."""
        for req_id in request_ids:
            self.state.pop(req_id, None)

    def _record(self,
                num_active: int,
                num_warm: int,
                target_value: Optional[float],
                k_out: Optional[int],
                disabled_streak: int,
                intended_k: Optional[int] = None) -> None:
        if not self.record_history and self._history_file is None:
            return
        record: dict[str, Any] = {
            "step": self._step_counter,
            "num_active": num_active,
            "num_warm": num_warm,
            "target_value": target_value,
            "k": k_out,
            "disabled_streak": disabled_streak,
        }
        if intended_k is not None:
            record["intended_k"] = intended_k
        if self.record_history:
            self.history.append(record)
        if self._history_file is not None:
            try:
                self._history_file.write(json.dumps(record) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        if self._history_file is None:
            return
        try:
            self._history_file.close()
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._history_file = None

    def __del__(self) -> None:
        self.close()

    def next_k(
        self,
        active_request_ids: Sequence[str],
        default_k: int,
    ) -> Optional[int]:
        self._step_counter += 1
        active_ids = list(dict.fromkeys(active_request_ids))
        if not active_ids:
            self._record(0, 0, None, None, self._disabled_streak)
            return None

        full_k = min(self.k_max, default_k)
        warm_values = [
            self.state[req_id] for req_id in active_ids
            if req_id in self.state
        ]
        if not warm_values:
            self._disabled_streak = 0
            k_out = int(default_k)
            self._record(len(active_ids), 0, None, k_out, 0,
                         intended_k=k_out)
            return k_out

        values = np.asarray(warm_values, dtype=np.float32)
        target = _throughput_argmax(values, k_max=self.k_max,
                                    cost_ratio=self.cost_ratio)

        if target < self.disable_threshold:
            self._disabled_streak += 1
            k_out = None
            if self._disabled_streak >= self.probe_interval:
                self._disabled_streak = 0
                k_out = self.k_min
            self._record(len(active_ids), len(warm_values), float(target),
                         k_out, self._disabled_streak,
                         intended_k=k_out)
            return k_out

        self._disabled_streak = 0
        if self.rounding == "ceil":
            k = int(np.ceil(target))
        elif self.rounding == "round":
            k = int(np.round(target))
        else:
            k = int(np.floor(target))
        k_out = int(np.clip(k, self.k_min, full_k))
        self._record(len(active_ids), len(warm_values), float(target),
                     k_out, 0, intended_k=k_out)
        return k_out
