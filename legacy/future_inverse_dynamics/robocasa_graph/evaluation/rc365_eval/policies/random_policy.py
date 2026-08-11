"""Random zero-centered control baseline."""

import numpy as np

from ..policy_api import BasePolicy


class RandomPolicy(BasePolicy):
    def act(self, obs):
        return np.zeros(12, dtype=np.float32)
