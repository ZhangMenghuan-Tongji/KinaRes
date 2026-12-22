"""Command-line interface for KinaRes."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from . import (
    __version__,
    calculate_resolution,
    greedy_e_optimal_design,
    information_spectrum,
    observations_from_matrix,
    observations_from_sites,
)
from .io import read_table, sha256, write_results


def _add_columns(parser):
    parser.add_argument("--kinase-column", default="kinase")
    parser.add_argument("--substrate-column", default="site", help="Site column in the network")


def _add_observations(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--matrix", type=Path, help="Wide quantitative phosphosite matrix; finite values are observed")
    group.add_argument("--sites", type=Path, help="Observed site list or long sample/site table")
    parser.add_argument("--site-column", default="site", help="Site column in the observation input")
    parser.add_argument("--sample-column", default="sample_id", help="Sample column for --sites; absent means one sample")


def _load_observations(args):
    path = args.matrix or args.sites
    raw = read_table(path)
    if args.matrix is not None:
        if args.site_column not in raw:
            raise ValueError(f"matrix must contain site column {args.site_column!r}")
        observations = observations_from_matrix(raw.set_index(args.site_column))
        input_type = "matrix"
    else:
        if args.sample_column != "sample_id" and args.sample_column not in raw:
            raise ValueError(f"site table must contain requested sample column {args.sample_column!r}")
        if args.site_column == args.sample_column:
            raise ValueError("site and sample column names must be distinct")
        observations = observations_from_sites(raw, site_column=args.site_column, sample_column=args.sample_column)
        input_type = "site_list"
    return observations, path, input_type


def _parse_kinases(text):
    kinases = [x.strip() for x in text.split(",") if x.strip()]
    if len(kinases) < 2 or len(set(kinases)) != len(kinases):
        raise ValueError("--kinases requires at least two unique comma-separated identifiers")
    return kinases


def _prepare_out(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"output path must be a new or empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _software_metadata():
    return {
        "kinares_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


def _write_metadata(path, values):
    Path(path).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def _run_resolution(args):
    network = read_table(args.network)
    observations, input_path, input_type = _load_observations(args)
    result = calculate_resolution(
        network,
        observations,
        min_substrates=args.min_substrates,
        include_pairs=args.pairwise,
        kinase_column=args.kinase_column,
        substrate_column=args.substrate_column,
    )
    write_results(result, args.out, {
        "kinares_version": __version__,
        "command": "resolution",
        "input_type": input_type,
        "network_file": args.network.name,
        "network_sha256": sha256(args.network),
        "observation_file": input_path.name,
        "observation_sha256": sha256(input_path),
        "min_substrates": args.min_substrates,
        "include_pairs": args.pairwise,
        "kinase_column": args.kinase_column,
        "substrate_column": args.substrate_column,
        "site_column": args.site_column,
        "sample_column": args.sample_column,
    })
    print(f"KinaRes: {len(result.sample_summary)} sample(s), "
          f"{result.resolution.R.notna().sum()} evaluable kinase-sample scores. Results: {args.out}")
    if result.sample_summary.n_observed_network_sites.eq(0).all():
        print("Warning: no observed phosphosite IDs matched the network. Check identifier conventions.", file=sys.stderr)


def _run_spectrum(args):
    network = read_table(args.network)
    observations, input_path, input_type = _load_observations(args)
    kinases = _parse_kinases(args.kinases)
    result = information_spectrum(
        network, observations, kinases,
        min_substrates=args.min_substrates,
        kinase_column=args.kinase_column, substrate_column=args.substrate_column,
    )
    out = _prepare_out(args.out)
    result.summary.to_csv(out / "spectrum_summary.csv", index=False, na_rep="", float_format="%.17g")
    result.modes.to_csv(out / "activity_modes.csv", index=False, na_rep="", float_format="%.17g")
    metadata = dict(_software_metadata(), command="spectrum", kinases=kinases,
                    min_substrates=args.min_substrates,
                    input_type=input_type, network_file=args.network.name,
                    network_sha256=sha256(args.network), observation_file=input_path.name,
                    observation_sha256=sha256(input_path))
    _write_metadata(out / "run_metadata.json", metadata)
    print(f"KinaRes: {int(result.summary.included.sum())} of {len(result.summary)} sample(s) "
          f"included in information spectra. Results: {out}")


def _run_design(args):
    observed_network = read_table(args.observed_network)
    candidate_network = read_table(args.candidate_network)
    observed_table = read_table(args.observed_sites)
    if args.site_column not in observed_table:
        raise ValueError(f"observed-site table must contain column {args.site_column!r}")
    kinases = _parse_kinases(args.kinases)
    result = greedy_e_optimal_design(
        observed_network, candidate_network, observed_table[args.site_column], kinases, args.budget,
        kinase_column=args.kinase_column, substrate_column=args.substrate_column,
    )
    out = _prepare_out(args.out)
    result.selection.to_csv(out / "selected_sites.csv", index=False, na_rep="", float_format="%.17g")
    result.initial_information.to_csv(out / "initial_information_matrix.csv", index=True, float_format="%.17g")
    result.final_information.to_csv(out / "final_information_matrix.csv", index=True, float_format="%.17g")
    metadata = dict(_software_metadata(), command="design", kinases=kinases, budget=args.budget,
                    observed_network_file=args.observed_network.name,
                    observed_network_sha256=sha256(args.observed_network),
                    candidate_network_file=args.candidate_network.name,
                    candidate_network_sha256=sha256(args.candidate_network),
                    observed_sites_file=args.observed_sites.name,
                    observed_sites_sha256=sha256(args.observed_sites))
    _write_metadata(out / "run_metadata.json", metadata)
    print(f"KinaRes: selected {len(result.selection)} candidate site(s). Results: {out}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="kinares",
        description="Resolution-aware analysis of kinase activity inference from phosphoproteomic coverage.",
    )
    parser.add_argument("--version", action="version", version=f"KinaRes {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolution = subparsers.add_parser("resolution", help="Calculate pairwise structural resolution")
    resolution.add_argument("--network", type=Path, required=True, help="CSV/TSV kinase-substrate edge table")
    _add_observations(resolution)
    _add_columns(resolution)
    resolution.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    resolution.add_argument("--min-substrates", type=int, default=5,
                            help="Minimum observed sites for focal and competing kinases (default: 5)")
    resolution.add_argument("--pairwise", action="store_true", help="Also export all eligible pairwise cosines")
    resolution.set_defaults(handler=_run_resolution)

    spectrum = subparsers.add_parser("spectrum", help="Decompose structural information across activity modes")
    spectrum.add_argument("--network", type=Path, required=True, help="CSV/TSV kinase-substrate edge table")
    _add_observations(spectrum)
    _add_columns(spectrum)
    spectrum.add_argument("--kinases", required=True, help="Comma-separated kinase identifiers in mode order")
    spectrum.add_argument("--min-substrates", type=int, default=5,
                          help="Minimum observed sites required for every selected kinase (default: 5)")
    spectrum.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    spectrum.set_defaults(handler=_run_spectrum)

    design = subparsers.add_parser("design", help="Select sites by greedy E-optimal design")
    design.add_argument("--observed-network", type=Path, required=True,
                        help="Network used for the currently observed sites")
    design.add_argument("--candidate-network", type=Path, required=True,
                        help="Network containing candidate site memberships")
    design.add_argument("--observed-sites", type=Path, required=True, help="Single-column table of observed sites")
    design.add_argument("--kinases", required=True, help="Comma-separated kinase identifiers")
    design.add_argument("--budget", type=int, required=True, help="Maximum number of candidate sites to select")
    design.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    design.add_argument("--site-column", default="site")
    _add_columns(design)
    design.set_defaults(handler=_run_design)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.exit(2, f"KinaRes error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
