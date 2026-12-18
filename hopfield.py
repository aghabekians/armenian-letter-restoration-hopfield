"""Discrete Hopfield network with Hebbian learning."""

import numpy as np


class HopfieldNetwork:
    def __init__(self):
        self.weights = None

    def fit(self, patterns):
        patterns = np.asarray(patterns)

        if patterns.ndim != 2 or not all(patterns.shape):
            raise ValueError("Expected a non-empty matrix of patterns.")
        if not np.isin(patterns, [-1, 1]).all():
            raise ValueError("Patterns must contain only -1 and +1.")

        n_neurons = patterns.shape[1]
        self.weights = np.zeros((n_neurons, n_neurons), dtype=np.int64)

        # Hebbian learning: sum the outer products of the stored patterns.
        for pattern in patterns.astype(np.int64):
            self.weights += np.outer(pattern, pattern)

        np.fill_diagonal(self.weights, 0)
        return self

    def _check_state(self, state):
        if self.weights is None:
            raise RuntimeError("Fit the network before using it.")

        state = np.asarray(state)
        if state.shape != (len(self.weights),):
            raise ValueError("State size does not match the network.")
        if not np.isin(state, [-1, 1]).all():
            raise ValueError("State must contain only -1 and +1.")

        return state.astype(np.int64)

    def energy(self, state):
        state = self._check_state(state)
        return float(-0.5 * (state @ self.weights @ state))

    def restore(self, noisy_pattern, max_sweeps=100):
        """Return the stable pattern and energy after each full sweep."""
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive.")

        state = self._check_state(noisy_pattern)
        energies = [self.energy(state)]

        for _ in range(max_sweeps):
            previous = state.copy()

            # Update neurons one at a time, using the latest state.
            for i in range(len(state)):
                field = self.weights[i] @ state
                if field > 0:
                    state[i] = 1
                elif field < 0:
                    state[i] = -1
                # A zero field leaves the neuron unchanged.

            energies.append(self.energy(state))

            if np.array_equal(previous, state):
                return state, energies

        raise RuntimeError("The network did not reach a fixed point.")


def add_noise(pattern, percent, rng):
    """Flip a specified percentage of distinct pixels."""
    if not 0 <= percent <= 100:
        raise ValueError("Noise must be between 0 and 100 percent.")

    noisy = np.asarray(pattern).copy()
    if noisy.ndim != 1 or not np.isin(noisy, [-1, 1]).all():
        raise ValueError("Expected a bipolar pattern.")

    count = round(noisy.size * percent / 100)
    indices = rng.choice(noisy.size, size=count, replace=False)
    noisy[indices] *= -1
    return noisy


def hamming_distance(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("Patterns must have the same shape.")
    return int(np.count_nonzero(first != second))
