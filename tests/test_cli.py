import unittest
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"out"
            args = [sys.executable, "-m", "kinares", "resolution", "--network", str(ROOT/"examples/kinase_substrate.csv"),
                    "--matrix", str(ROOT/"examples/phosphosites.csv"), "--out", str(out), "--pairwise"]
            run = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(pd.read_csv(out/"resolution.csv")), 12)
            self.assertEqual(len(pd.read_csv(out/"pairwise_cosine.csv")), 6)
            meta = json.loads((out/"run_metadata.json").read_text())
            self.assertEqual(meta["n_calculated_resolutions"], 6)
            self.assertEqual(len(meta["network_sha256"]), 64)
            repeat = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(repeat.returncode, 2)
            self.assertIn("empty directory", repeat.stderr)

    def test_tsv_and_custom_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = root/"net.tsv"
            pd.DataFrame({"source":["A","B"],"target":["001","002"]}).to_csv(net, sep="\t", index=False)
            sites = root/"sites.tsv"
            sites.write_text("phosphosite\n001\n002\n")
            out = root/"out"
            run = subprocess.run([sys.executable,"-m","kinares","resolution","--network",str(net),"--sites",str(sites),
                                  "--kinase-column","source","--substrate-column","target","--site-column","phosphosite",
                                  "--min-substrates","1","--out",str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            d = pd.read_csv(out/"resolution.csv")
            self.assertEqual(d.R.tolist(), [1,1])

    def test_duplicate_headers_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = root/"bad.csv"
            matrix.write_text("site,sample,sample\nS01,1,2\n")
            run = subprocess.run([sys.executable,"-m","kinares","resolution","--network",str(ROOT/"examples/kinase_substrate.csv"),
                                  "--matrix",str(matrix),"--out",str(root/"out")], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("duplicate column names", run.stderr)

    def test_malformed_csv_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = root/"bad.csv"
            matrix.write_text("site,sample\nS01,1,2\n")
            run = subprocess.run([sys.executable, "-m", "kinares", "resolution", "--network", str(ROOT/"examples/kinase_substrate.csv"),
                                  "--matrix", str(matrix), "--out", str(root/"out")], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("fields; expected", run.stderr)

    def test_spectrum_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "spectrum"
            run = subprocess.run([
                sys.executable, "-m", "kinares", "spectrum",
                "--network", str(ROOT / "examples/kinase_substrate.csv"),
                "--matrix", str(ROOT / "examples/phosphosites.csv"),
                "--kinases", "K_A,K_B", "--out", str(out),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            summary = pd.read_csv(out / "spectrum_summary.csv")
            self.assertEqual(len(summary), 3)
            self.assertEqual(summary.included.tolist(), [True, True, False])
            self.assertEqual(len(pd.read_csv(out / "activity_modes.csv")), 4)
            metadata = json.loads((out / "run_metadata.json").read_text())
            self.assertEqual(metadata["min_substrates"], 5)

    def test_design_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observed = root / "observed.csv"
            observed.write_text("site\nS01\nS02\nS03\nS04\nS05\nS06\n", encoding="utf-8")
            candidates = root / "candidates.csv"
            candidates.write_text(
                "kinase,site\nK_A,C01\nK_A,C02\nK_B,C02\nK_B,C03\n",
                encoding="utf-8",
            )
            out = root / "design"
            run = subprocess.run([
                sys.executable, "-m", "kinares", "design",
                "--observed-network", str(ROOT / "examples/kinase_substrate.csv"),
                "--candidate-network", str(candidates),
                "--observed-sites", str(observed),
                "--kinases", "K_A,K_B", "--budget", "2", "--out", str(out),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(pd.read_csv(out / "selected_sites.csv")), 2)
            self.assertTrue((out / "final_information_matrix.csv").exists())

    def test_minimal_example_matches_expected_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([
                sys.executable,
                str(ROOT / "examples/minimal_two_kinase/run_example.py"),
                "--out", tmp,
                "--check",
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Expected-output checks passed.", run.stdout)
            self.assertIn("Pairwise resolution: 0.200", run.stdout)


if __name__ == "__main__":
    unittest.main()
