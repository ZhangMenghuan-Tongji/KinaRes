"""Strict tabular input and auditable result export."""
import csv
import gzip
import hashlib
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import scipy
from .core import ResolutionResult


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    base = path.with_suffix("") if path.suffix.lower() == ".gz" else path
    delimiter = "\t" if base.suffix.lower() in {".tsv", ".txt"} else ","
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter, strict=True)
        header = next(reader, None)
        if header:
            for row in reader:
                if row and len(row) != len(header):
                    raise ValueError(f"{path}: row {reader.line_num} has {len(row)} fields; expected {len(header)}")
    if not header or any(not x.strip() for x in header):
        raise ValueError(f"{path}: requires a nonempty named header")
    header = [x.strip() for x in header]
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names")
    frame = pd.read_csv(path, sep=delimiter, dtype=str, keep_default_na=False,
                        encoding="utf-8-sig", index_col=False, on_bad_lines="error")
    frame.columns = header
    return frame


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_results(result: ResolutionResult, out: Path, metadata: dict):
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"output path must be a new or empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for name, df, index in [
        ("resolution.csv", result.resolution, False),
        ("resolution_matrix.csv", result.resolution_matrix, True),
        ("substrate_count_matrix.csv", result.substrate_count_matrix, True),
        ("sample_summary.csv", result.sample_summary, False),
    ]:
        df.to_csv(out / name, index=index, na_rep="", float_format="%.17g")
    if result.pairwise is not None:
        result.pairwise.to_csv(out / "pairwise_cosine.csv", index=False, float_format="%.17g")
    info = dict(metadata, n_unique_network_edges=result.n_unique_network_edges,
                n_network_kinases=result.resolution_matrix.shape[1],
                n_samples=result.resolution_matrix.shape[0],
                n_calculated_resolutions=int(result.resolution.R.notna().sum()),
                python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, scipy=scipy.__version__)
    (out / "run_metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
