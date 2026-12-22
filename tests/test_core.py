import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from kinares import calculate_resolution, observations_from_matrix, observations_from_sites

ROOT = Path(__file__).resolve().parents[1]


class TestResolution(unittest.TestCase):
    def setUp(self):
        self.net = pd.read_csv(ROOT/"examples/kinase_substrate.csv")
        self.mat = pd.read_csv(ROOT/"examples/phosphosites.csv", index_col="site")
        self.obs = observations_from_matrix(self.mat)

    def test_example(self):
        r = calculate_resolution(self.net, self.obs, include_pairs=True)
        self.assertAlmostEqual(r.resolution_matrix.loc["sample_1", "K_A"], 0.2)
        self.assertAlmostEqual(r.resolution_matrix.loc["sample_2", "K_A"], 0.4)
        self.assertAlmostEqual(r.resolution_matrix.loc["sample_1", "K_C"], 1)
        self.assertTrue(r.resolution_matrix.loc["sample_3"].isna().all())
        self.assertEqual(len(r.pairwise), 6)
        self.assertEqual(r.sample_summary.loc[0, "n_unmatched_observed_sites"], 1)
        long = r.resolution.set_index(["sample_id", "kinase"])
        self.assertEqual(long.loc[("sample_1", "K_A"), "n_shared"], 4)
        self.assertEqual(long.loc[("sample_1", "K_A"), "nearest_competitor"], "K_B")
        self.assertEqual(long.loc[("sample_3", "K_C"), "status"], "no_evaluable_competitor")
        self.assertEqual(long.loc[("sample_3", "K_A"), "status"], "insufficient_substrates")

    def test_list_matches_matrix(self):
        sites = pd.read_csv(ROOT/"examples/observed_sites.csv")
        r1 = calculate_resolution(self.net, self.obs, include_pairs=True)
        r2 = calculate_resolution(self.net, observations_from_sites(sites), include_pairs=True)
        for name in ["resolution", "resolution_matrix", "substrate_count_matrix", "sample_summary", "pairwise"]:
            assert_frame_equal(getattr(r1, name), getattr(r2, name))

    def test_duplicate_edges_and_sites(self):
        edges = pd.concat([self.net, self.net.iloc[[0]]], ignore_index=True)
        mat = pd.concat([self.mat, self.mat.iloc[[0]]])
        a = calculate_resolution(self.net, self.obs)
        b = calculate_resolution(edges, observations_from_matrix(mat))
        assert_frame_equal(a.resolution, b.resolution)
        self.assertEqual(a.n_unique_network_edges, b.n_unique_network_edges)

    def test_duplicate_site_uses_logical_or(self):
        matrix = pd.DataFrame({"x":[np.nan, 0], "y":[1, np.nan]}, index=["S01","S01"])
        obs = observations_from_matrix(matrix)
        self.assertTrue(obs.loc["S01","x"])
        self.assertTrue(obs.loc["S01","y"])
        self.assertEqual(len(obs), 1)

    def test_identical_and_ties(self):
        net = pd.DataFrame({"kinase": ["Z"]*5+["A"]*5+["B"]*5,
                            "site": [f"s{i}" for i in range(5)] * 3})
        obs = pd.DataFrame({"s": [True]*5}, index=[f"s{i}" for i in range(5)])
        r = calculate_resolution(net, obs)
        self.assertTrue(np.allclose(r.resolution_matrix, 0, atol=1e-15))
        d = r.resolution.set_index("kinase")
        self.assertEqual(d.loc["Z", "nearest_competitor"], "A")
        self.assertEqual(d.loc["Z", "n_tied_competitors"], 2)

    def test_both_kinases_must_meet_threshold(self):
        network = pd.DataFrame({"kinase": ["A"]*5 + ["B"]*4 + ["C"]*5,
                                "site": [f"s{i}" for i in range(5)] + [f"s{i}" for i in range(4)] + [f"t{i}" for i in range(5)]})
        obs = pd.DataFrame({"sample": True}, index=[f"s{i}" for i in range(5)] + [f"t{i}" for i in range(5)])
        r = calculate_resolution(network, obs)
        self.assertEqual(r.resolution_matrix.loc["sample", "A"], 1)
        self.assertTrue(np.isnan(r.resolution_matrix.loc["sample", "B"]))
        r2 = calculate_resolution(network, obs, min_substrates=4)
        self.assertAlmostEqual(r2.resolution_matrix.loc["sample", "A"], 1-4/np.sqrt(20))

    def test_no_matching_sites(self):
        r = calculate_resolution(self.net, pd.DataFrame({"s":[True]}, index=["UNKNOWN"]), include_pairs=True)
        self.assertTrue(r.resolution_matrix.isna().all().all())
        self.assertEqual(r.substrate_count_matrix.to_numpy().sum(), 0)
        self.assertTrue(r.pairwise.empty)
        self.assertEqual(r.sample_summary.loc[0, "n_unmatched_observed_sites"], 1)

    def test_empty_observation_matrix(self):
        r = calculate_resolution(self.net, pd.DataFrame({"s": [False]}, index=["S01"]))
        self.assertTrue(r.resolution_matrix.isna().all().all())
        self.assertEqual(r.sample_summary.loc[0, "n_observed_sites"], 0)

    def test_zero_and_missing_tokens(self):
        matrix = pd.DataFrame({"x":["0", "", "NA", "NaN", "-2", ".", "null"]}, index=list("abcdefg"))
        mask = observations_from_matrix(matrix)
        self.assertEqual(mask.x.tolist(), [True, False, False, False, True, False, False])

    def test_invalid_response(self):
        for invalid in ["wrong", "Inf", np.inf, True]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    observations_from_matrix(pd.DataFrame({"x":[invalid]}, index=["s"]))

    def test_invalid_network_and_threshold(self):
        for wrong in [0, -1, 2.5, True]:
            with self.subTest(wrong=wrong):
                with self.assertRaises(ValueError):
                    calculate_resolution(self.net, self.obs, min_substrates=wrong)
        with self.assertRaises(ValueError):
            calculate_resolution(pd.DataFrame({"kinase":["A"],"site":[None]}), self.obs)
        with self.assertRaises(ValueError):
            calculate_resolution(self.net, self.obs.astype(float))

    def test_order_independent(self):
        a = calculate_resolution(self.net, self.obs)
        b = calculate_resolution(self.net.sample(frac=1, random_state=7), self.obs.sample(frac=1, random_state=8))
        assert_frame_equal(a.resolution, b.resolution)


if __name__ == "__main__":
    unittest.main()
