"""Long-term transition memory: what the operator said about each pair and
each transition type, kept across sets (djai-perform Phase 6).

The model only turns words into a verdict (:mod:`djai.intent`, or
:func:`djai.feedback.parse_phrase` without it). Everything here is plain
arithmetic on those verdicts, so scoring stays deterministic.

Each key holds one weight in ``[-MEMORY_BOUND, MEMORY_BOUND]``. A verdict
moves it by at most ``MEMORY_STEP`` -- an exponential moving average,
``w <- (1 - MEMORY_DECAY) * w + MEMORY_STEP * signal`` -- so one comment
never flips behaviour, and old verdicts fade as new ones arrive:

* ``pair/<a>><b>``: this hand-over, A into B (picks; signal +1 worked, -1 not)
* ``type/<family>``: this kind of transition (generated shapes and presets)
* ``timing/<family>``: +1 too early (start later), -1 too late

The file is JSON (``TRANSITION_MEMORY_PATH``), written whole on each update
by a rename, so a crash leaves the old file or the new one, never half.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from djai import config

#: verdict -> (type/pair signal, timing signal)
SIGNALS: dict[str, tuple[float, float]] = {
    "worked": (1.0, 0.0),
    "didnt": (-1.0, 0.0),
    "more_like_this": (1.0, 0.0),
    "less_like_this": (-1.0, 0.0),
    "too_early": (0.0, 1.0),
    "too_late": (0.0, -1.0),
}


def family_of(style: str | None) -> str:
    """The transition type a verdict is about: a generated shape's family
    (``gen_echo_out+preview`` -> ``echo_out``), else the style itself."""
    s = str(style or "").split("+", 1)[0]
    return s[4:] if s.startswith("gen_") else s


class Memory:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or config.TRANSITION_MEMORY_PATH)
        self._lock = threading.Lock()
        self.weights: dict[str, dict] = {}
        try:
            self.weights = json.loads(self.path.read_text(encoding="utf-8")).get("weights", {})
        except (OSError, ValueError):
            self.weights = {}

    def get(self, key: str) -> float:
        return float(self.weights.get(key, {}).get("w", 0.0))

    def pair_bias(self, a_id: str, b_id: str) -> float:
        return self.get(f"pair/{a_id}>{b_id}")

    def type_bias(self, family: str) -> float:
        return self.get(f"type/{family}")

    def timing_bias(self, family: str) -> float:
        return self.get(f"timing/{family}")

    def _update(self, key: str, signal: float) -> float:
        row = self.weights.setdefault(key, {"w": 0.0, "n": 0})
        bound = config.MEMORY_BOUND
        w = (1.0 - config.MEMORY_DECAY) * float(row["w"]) + config.MEMORY_STEP * float(signal)
        row["w"] = round(max(-bound, min(bound, w)), 6)
        row["n"] = int(row["n"]) + 1
        row["t"] = round(time.time(), 1)
        return row["w"]

    def record(self, verdict: str, a_id: str | None, b_id: str | None, style: str | None) -> dict:
        """Apply one structured verdict. Returns ``{key: new weight}``."""
        if verdict not in SIGNALS:
            raise ValueError(f"unknown verdict {verdict!r}")
        main, timing = SIGNALS[verdict]
        family = family_of(style)
        changed = {}
        with self._lock:
            if main:
                if a_id and b_id:
                    key = f"pair/{a_id}>{b_id}"
                    changed[key] = self._update(key, main)
                if family:
                    key = f"type/{family}"
                    changed[key] = self._update(key, main)
            if timing and family:
                key = f"timing/{family}"
                changed[key] = self._update(key, timing)
            self._save()
        return changed

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"v": 1, "weights": self.weights}, indent=1, sort_keys=True),
                       encoding="utf-8")
        os.replace(tmp, self.path)
