"""Local ARC color/shape guard around the unchanged upstream pass@2 scorer."""
import numpy as np

from .arc import valid_grid


def protect_verifier(module):
    original = module.pass_at_2_accuracy_single

    def checked(attempts, ground_truth):
        valid = [valid_grid(attempt) for attempt in attempts]
        safe = [attempt if okay else np.empty((0, 0), dtype=int)
                for attempt, okay in zip(attempts, valid)]
        score, diagnostics = original(safe, ground_truth)
        for index, okay in enumerate(valid):
            if not okay:
                diagnostics[index]['invalid_grid'] = 'Expected a rectangular 1–30 grid of integer colors 0–9, excluding booleans.'
        return score, diagnostics

    module.pass_at_2_accuracy_single = checked
