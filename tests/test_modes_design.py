import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from kinares import (
    greedy_e_optimal_design,
    information_spectrum,
    project_activity_modes,
)


class TestInformationModes(unittest.TestCase):
    def setUp(self):
        self.network = pd.DataFrame({
            "kinase": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "site": ["a", "b", "s1", "s1", "s2", "s2", "x", "x"],
        })

    def test_common_and_contrast_information(self):
        observations = pd.DataFrame({"sample": True}, index=["a", "b", "s1", "s2"])
        result = information_spectrum(self.network, observations, ["A", "B"], min_substrates=1)
        eigenvalues = result.modes.eigenvalue.to_numpy()
        self.assertTrue(np.allclose(eigenvalues, [5, 1]))
        self.assertAlmostEqual(result.summary.loc[0, "dominant_information_fraction"], 5 / 6)
        self.assertAlmostEqual(result.summary.loc[0, "effective_rank"], 36 / 26)
        self.assertAlmostEqual(result.summary.loc[0, "dominant_common_alignment"], 1)
        dominant = result.modes.loc[0, ["loading_A", "loading_B"]].to_numpy(dtype=float)
        contrast = result.modes.loc[1, ["loading_A", "loading_B"]].to_numpy(dtype=float)
        self.assertTrue(np.allclose(dominant, [1 / np.sqrt(2)] * 2))
        self.assertTrue(np.allclose(contrast, [1 / np.sqrt(2), -1 / np.sqrt(2)]))

    def test_rank_deficient_signatures(self):
        observations = pd.DataFrame({"sample": True}, index=["s1", "s2", "x"])
        result = information_spectrum(self.network, observations, ["A", "B"], min_substrates=1)
        self.assertEqual(result.summary.loc[0, "matrix_rank"], 1)
        self.assertAlmostEqual(result.modes.loc[1, "eigenvalue"], 0)

    def test_default_minimum_substrate_requirement(self):
        observations = pd.DataFrame({"sample": True}, index=["a", "b", "s1", "s2"])
        result = information_spectrum(self.network, observations, ["A", "B"])
        self.assertFalse(bool(result.summary.loc[0, "included"]))
        self.assertEqual(result.summary.loc[0, "status"], "insufficient_substrates")
        self.assertEqual(result.summary.loc[0, "minimum_observed_substrates"], 3)
        self.assertTrue(result.modes.empty)

    def test_invalid_minimum_substrate_requirement(self):
        observations = pd.DataFrame({"sample": True}, index=["a", "b"])
        with self.assertRaises(ValueError):
            information_spectrum(self.network, observations, ["A", "B"], min_substrates=0)

    def test_project_activity_modes(self):
        activity = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=["s1", "s2"])
        modes = pd.DataFrame({"A": [1 / np.sqrt(2), 1 / np.sqrt(2)],
                              "B": [1 / np.sqrt(2), -1 / np.sqrt(2)]},
                             index=["common", "contrast"])
        projected = project_activity_modes(activity, modes)
        expected = pd.DataFrame({"common": [4 / np.sqrt(2), 6 / np.sqrt(2)],
                                 "contrast": [-2 / np.sqrt(2), -2 / np.sqrt(2)]},
                                index=["s1", "s2"])
        assert_frame_equal(projected, expected)


class TestDesign(unittest.TestCase):
    def test_unique_site_improves_weak_direction(self):
        observed = pd.DataFrame({
            "kinase": ["A", "B", "A", "B", "A", "B"],
            "site": ["a", "b", "s1", "s1", "s2", "s2"],
        })
        candidates = pd.DataFrame({
            "kinase": ["A", "A", "B", "A", "B"],
            "site": ["c_unique_a", "c_shared", "c_shared", "c_unique_b", "c_unique_b"],
        })
        result = greedy_e_optimal_design(
            observed, candidates, ["a", "b", "s1", "s2"], ["A", "B"], budget=1,
        )
        self.assertEqual(result.selection.loc[0, "site"], "c_unique_a")
        self.assertAlmostEqual(result.selection.loc[0, "minimum_eigenvalue_before"], 1)
        self.assertAlmostEqual(result.selection.loc[0, "minimum_eigenvalue_after"], (7 - np.sqrt(17)) / 2)
        self.assertGreater(result.selection.loc[0, "worst_pair_resolution_gain"], 0)

    def test_validation(self):
        network = pd.DataFrame({"kinase": ["A", "B"], "site": ["a", "b"]})
        with self.assertRaises(ValueError):
            greedy_e_optimal_design(network, network, ["a", "b"], ["A", "B"], budget=0)

    def test_manuscript_tie_rule_uses_lexicographic_pattern(self):
        observed = pd.DataFrame({
            "kinase": ["K1", "K2", "K3"],
            "site": ["O1", "O2", "O3"],
        })
        candidates = pd.DataFrame({
            "kinase": ["K1", "K1", "K2"],
            "site": ["A", "B", "B"],
        })
        result = greedy_e_optimal_design(
            observed, candidates, ["O1", "O2", "O3"], ["K1", "K2", "K3"], budget=1,
        )
        self.assertEqual(result.selection.loc[0, "site"], "A")
        self.assertEqual(result.selection.loc[0, "membership_pattern"], "100")
        self.assertEqual(result.selection.loc[0, "n_tied_patterns"], 2)
        self.assertAlmostEqual(result.selection.loc[0, "minimum_eigenvalue_after"], 1)


if __name__ == "__main__":
    unittest.main()
