"""Calibration of similarities into belief weights.

A calibration is a logistic regression fitted by scripts/fit_calibration.py on the train half.
It maps the similarity of two tracklets to the log-odds that they are the same person.
Log-odds are the right weights for correlation clustering: minimizing the weight of the
disagreeing edges finds the most likely partition.
"""

import json
from pathlib import Path

# Largest absolute weight (log-odds of p = 0.999), so no single belief overrules all the others
MAX_WEIGHT = 7.0


class Calibration:
    """Map a similarity to a belief weight."""

    def __init__(self, path):
        params = json.loads(Path(path).read_text())
        self.scale = params["scale"]
        self.bias = params["bias"]

    def weight(self, sim):
        """Return the clipped log-odds that two tracklets with this similarity are the same person."""
        return max(-MAX_WEIGHT, min(MAX_WEIGHT, self.scale * sim + self.bias))
