#!/usr/bin/env python3
"""Run the two-kinase example and optionally check its output."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from kinares import (
    calculate_resolution,
    greedy_e_optimal_design,
    information_spectrum,
    observations_from_matrix,
)


ROOT = Path(__file__).resolve().parent


def write_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, na_rep="", float_format="%.17g")


def check_table(actual: pd.DataFrame, expected_path: Path) -> None:
    expected = pd.read_csv(expected_path, dtype={"membership_pattern": "string"})
    actual = actual.copy()
    if "membership_pattern" in actual:
        actual["membership_pattern"] = actual["membership_pattern"].astype("string")
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def check_summary(actual: dict, expected: dict) -> None:
    for key in ["pairwise_resolution", "dominant_information_fraction", "final_minimum_eigenvalue"]:
        if not math.isclose(actual[key], expected[key], rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"{key} mismatch: {actual[key]!r} != {expected[key]!r}")
    if len(actual["information_eigenvalues"]) != len(expected["information_eigenvalues"]):
        raise AssertionError("information-eigenvalue count mismatch")
    for actual_value, expected_value in zip(actual["information_eigenvalues"], expected["information_eigenvalues"]):
        if not math.isclose(actual_value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"eigenvalue mismatch: {actual_value!r} != {expected_value!r}")
    if actual["selected_sites"] != expected["selected_sites"]:
        raise AssertionError(f"selected-site mismatch: {actual['selected_sites']!r} != {expected['selected_sites']!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--check", action="store_true", help="Compare outputs with the expected tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    network = pd.read_csv(ROOT / "kinase_substrate.csv", dtype=str)
    matrix = pd.read_csv(ROOT / "phosphosite_matrix.csv", index_col="site")
    observed_sites = pd.read_csv(ROOT / "observed_sites.csv", dtype=str)["site"]
    candidates = pd.read_csv(ROOT / "candidate_sites.csv", dtype=str)
    observations = observations_from_matrix(matrix)

    resolution = calculate_resolution(
        network, observations, min_substrates=5, include_pairs=True,
    )
    spectrum = information_spectrum(
        network, observations, ["K_A", "K_B"], min_substrates=5,
    )
    design = greedy_e_optimal_design(
        network, candidates, observed_sites, ["K_A", "K_B"], budget=2,
    )

    tables = {
        "resolution.csv": resolution.resolution,
        "spectrum_summary.csv": spectrum.summary,
        "selected_sites.csv": design.selection,
    }
    for name, frame in tables.items():
        write_table(frame, args.out / name)

    eigenvalues = spectrum.modes.sort_values("mode").eigenvalue.tolist()
    summary = {
        "pairwise_resolution": float(resolution.resolution.R.min()),
        "information_eigenvalues": eigenvalues,
        "dominant_information_fraction": float(spectrum.summary.loc[0, "dominant_information_fraction"]),
        "selected_sites": design.selection.site.tolist(),
        "final_minimum_eigenvalue": float(design.selection.iloc[-1].minimum_eigenvalue_after),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.check:
        for name, frame in tables.items():
            check_table(frame, ROOT / "expected" / name)
        expected_summary = json.loads((ROOT / "expected" / "summary.json").read_text(encoding="utf-8"))
        check_summary(summary, expected_summary)
        print("Expected-output checks passed.")

    print(f"Pairwise resolution: {summary['pairwise_resolution']:.3f}")
    print("Information eigenvalues: " + ", ".join(f"{x:.3f}" for x in eigenvalues))
    print(f"Dominant information fraction: {summary['dominant_information_fraction']:.3f}")
    print("Selected candidate sites: " + ", ".join(summary["selected_sites"]))
    print(f"Final minimum eigenvalue: {summary['final_minimum_eigenvalue']:.3f}")
    print(f"Results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
