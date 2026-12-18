import unittest

import numpy as np

from hopfield import HopfieldNetwork, add_noise, hamming_distance
from patterns import load_patterns


class HopfieldTests(unittest.TestCase):
    def setUp(self):
        self.patterns = load_patterns()
        self.network = HopfieldNetwork().fit(list(self.patterns.values()))
        self.rng = np.random.default_rng(42)

    def test_original_patterns(self):
        self.assertEqual(list(self.patterns), ["Ա", "Գ", "Շ", "Ո", "Փ", "Ք"])
        for pattern in self.patterns.values():
            self.assertEqual(pattern.shape, (144,))
            self.assertTrue(np.isin(pattern, [-1, 1]).all())

    def test_weights_are_symmetric_with_no_self_connections(self):
        weights = self.network.weights
        self.assertEqual(weights.shape, (144, 144))
        np.testing.assert_array_equal(weights, weights.T)
        np.testing.assert_array_equal(np.diag(weights), np.zeros(144))

    def test_stored_patterns_are_fixed_points(self):
        for letter, pattern in self.patterns.items():
            with self.subTest(letter=letter):
                restored, energies = self.network.restore(pattern)
                np.testing.assert_array_equal(restored, pattern)
                self.assertEqual(energies[0], energies[-1])

    def test_noise_flips_exact_number_without_mutation(self):
        original = self.patterns["Ա"]
        copy = original.copy()
        noisy = add_noise(original, 20, self.rng)
        self.assertEqual(hamming_distance(original, noisy), 29)
        np.testing.assert_array_equal(original, copy)

    def test_noise_boundaries(self):
        pattern = self.patterns["Գ"]
        np.testing.assert_array_equal(add_noise(pattern, 0, self.rng), pattern)
        np.testing.assert_array_equal(add_noise(pattern, 100, self.rng), -pattern)

    def test_reference_demo_recovers_all_six_letters(self):
        for letter, original in self.patterns.items():
            with self.subTest(letter=letter):
                noisy = add_noise(original, 20, self.rng)
                restored, energies = self.network.restore(noisy)
                np.testing.assert_array_equal(restored, original)
                self.assertTrue(np.all(np.diff(energies) <= 0))

    def test_energy_is_nonincreasing_even_at_high_noise(self):
        for original in self.patterns.values():
            noisy = add_noise(original, 50, self.rng)
            restored, energies = self.network.restore(noisy)
            self.assertTrue(np.all(np.diff(energies) <= 0))
            stable, _ = self.network.restore(restored)
            np.testing.assert_array_equal(stable, restored)

    def test_zero_field_keeps_previous_state(self):
        network = HopfieldNetwork().fit([[1]])
        restored, _ = network.restore([-1])
        np.testing.assert_array_equal(restored, [-1])

    def test_invalid_inputs(self):
        with self.assertRaises(RuntimeError):
            HopfieldNetwork().restore([1])
        with self.assertRaises(ValueError):
            HopfieldNetwork().fit([[0, 1]])
        with self.assertRaises(ValueError):
            self.network.restore([1])
        with self.assertRaises(ValueError):
            add_noise(self.patterns["Ա"], 120, self.rng)


if __name__ == "__main__":
    unittest.main()
