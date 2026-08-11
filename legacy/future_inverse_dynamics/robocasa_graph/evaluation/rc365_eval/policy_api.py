"""Policy interface for RoboCasa365 closed-loop evaluation.

Implement BasePolicy and register it in policies/__init__.py to evaluate your
own model. The runner calls `reset` once per episode and `act` at 20 Hz; `act`
must return a single action in DATASET order (see conventions.py) — the runner
handles conversion to the env layout.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EvalObs:
    t: int                                   # env step (20 Hz)
    images: dict                             # {camera: uint8 [256,256,3] RGB}
    state: np.ndarray                        # (16,) observation.state layout
    instruction: str = ""


@dataclass
class EpisodeMeta:
    task: str
    instruction: str
    seed: int
    horizon: int
    extra: dict = field(default_factory=dict)


class BasePolicy:
    def reset(self, meta: EpisodeMeta):
        """Called once at episode start."""

    def act(self, obs: EvalObs) -> np.ndarray:
        """Return one (12,) action in DATASET order for this 20 Hz step."""
        raise NotImplementedError


class ChunkedPolicy(BasePolicy):
    """Receding-horizon helper: recompute a chunk every `replan_every` steps,
    execute it open-loop in between. Subclasses implement `plan(obs)->[K,12]`.
    """

    def __init__(self, replan_every: int = 5):
        self.replan_every = replan_every
        self._chunk = None
        self._ptr = 0

    def reset(self, meta: EpisodeMeta):
        self._chunk = None
        self._ptr = 0

    def plan(self, obs: EvalObs) -> np.ndarray:
        raise NotImplementedError

    def act(self, obs: EvalObs) -> np.ndarray:
        if self._chunk is None or self._ptr >= min(self.replan_every, len(self._chunk)):
            self._chunk = np.asarray(self.plan(obs))
            self._ptr = 0
        a = self._chunk[min(self._ptr, len(self._chunk) - 1)]
        self._ptr += 1
        return a
