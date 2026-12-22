"""Information spectra and activity-mode projections."""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
import pandas as pd

from .core import _ids, signature_matrix


@dataclass
class InformationSpectrumResult:
    """Per-sample information summaries and mode loadings."""
    summary: pd.DataFrame
    modes: pd.DataFrame


def _orient_modes(vectors: np.ndarray) -> np.ndarray:
    """Resolve arbitrary eigenvector signs deterministically."""
    vectors = vectors.copy()
    common = np.ones(vectors.shape[0], dtype=float) / np.sqrt(vectors.shape[0])
    for j in range(vectors.shape[1]):
        alignment = float(vectors[:, j] @ common)
        if alignment < -1e-12:
            vectors[:, j] *= -1
        elif abs(alignment) <= 1e-12:
            pivot = int(np.argmax(np.abs(vectors[:, j])))
            if vectors[pivot, j] < 0:
                vectors[:, j] *= -1
    return vectors


def information_spectrum(network: pd.DataFrame, observations: pd.DataFrame, kinases, *,
                         min_substrates: int = 5,
                         kinase_column: str = "kinase", substrate_column: str = "site") -> InformationSpectrumResult:
    """Decompose experiment-specific kinase-substrate information matrices.

    For each sample, the information matrix is ``W.T @ W`` for the selected
    kinases and observed phosphosites. Eigenvectors define orthogonal activity
    modes and eigenvalues quantify their structural information.

    A sample is included only when every selected kinase has at least
    ``min_substrates`` observed substrates. Ineligible samples remain in the
    summary table with no corresponding mode rows.
    """
    if not isinstance(min_substrates, Integral) or isinstance(min_substrates, bool) or min_substrates < 1:
        raise ValueError("min_substrates must be a positive integer")
    selected = _ids(kinases, "selected kinase")
    if len(selected) < 2:
        raise ValueError("information spectra require at least two kinases")
    if len(set(selected)) != len(selected):
        raise ValueError("selected kinase identifiers must be unique")
    if not isinstance(observations, pd.DataFrame) or observations.shape[1] == 0:
        raise ValueError("observations must be a Boolean DataFrame with at least one sample column")
    if not all(pd.api.types.is_bool_dtype(x) for x in observations.dtypes) or observations.isna().any().any():
        raise ValueError("observations must be Boolean without missing values")
    obs = observations.copy()
    obs.index = pd.Index(_ids(obs.index, "observation site"), name="site")
    obs.columns = _ids(obs.columns, "sample columns")
    if obs.columns.has_duplicates:
        raise ValueError("sample column identifiers must be unique")
    if obs.index.has_duplicates:
        obs = obs.groupby(level=0, sort=False).any()

    summaries, modes = [], []
    common = np.ones(len(selected), dtype=float) / np.sqrt(len(selected))
    loading_columns = [f"loading_{kinase}" for kinase in selected]
    for sample_id in obs.columns:
        observed_sites = obs.index[obs[sample_id]].tolist()
        w = signature_matrix(network, observed_sites, selected,
                             kinase_column=kinase_column, substrate_column=substrate_column)
        w_values = w.to_numpy(dtype=float)
        counts = np.square(w_values).sum(axis=0).astype(int)
        minimum_count = int(counts.min()) if len(counts) else 0
        if minimum_count < min_substrates:
            summaries.append({
                "sample_id": sample_id,
                "n_kinases": len(selected),
                "n_observed_module_sites": len(w),
                "minimum_observed_substrates": minimum_count,
                "included": False,
                "status": "insufficient_substrates",
                "matrix_rank": pd.NA,
                "trace_information": np.nan,
                "minimum_eigenvalue": np.nan,
                "maximum_eigenvalue": np.nan,
                "dominant_information_fraction": np.nan,
                "effective_rank": np.nan,
                "dominant_common_alignment": np.nan,
                "eigenvalue_tolerance": np.nan,
            })
            continue

        gram = w_values.T @ w_values
        eigenvalues, vectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        largest = max(float(eigenvalues[0]), 0.0)
        tolerance = np.finfo(float).eps * max(w_values.shape) * largest
        if np.any(eigenvalues < -tolerance):
            raise ValueError(f"information matrix for sample {sample_id!r} has a negative eigenvalue beyond tolerance")
        positive = eigenvalues > tolerance
        eigenvalues = np.where(positive, eigenvalues, 0.0)
        vectors = _orient_modes(vectors[:, order])
        total = float(eigenvalues.sum())
        fractions = eigenvalues / total if total > 0 else np.full(len(selected), np.nan)
        rank = int(positive.sum())
        effective_rank = float(total**2 / np.square(eigenvalues).sum()) if total > 0 else 0.0
        alignment = float(abs(vectors[:, 0] @ common)) if total > 0 else np.nan
        summaries.append({
            "sample_id": sample_id,
            "n_kinases": len(selected),
            "n_observed_module_sites": len(w),
            "minimum_observed_substrates": minimum_count,
            "included": True,
            "status": "ok",
            "matrix_rank": rank,
            "trace_information": total,
            "minimum_eigenvalue": float(eigenvalues[-1]),
            "maximum_eigenvalue": float(eigenvalues[0]),
            "dominant_information_fraction": float(fractions[0]) if total > 0 else np.nan,
            "effective_rank": effective_rank,
            "dominant_common_alignment": alignment,
            "eigenvalue_tolerance": tolerance,
        })
        for j, eigenvalue in enumerate(eigenvalues):
            row = {
                "sample_id": sample_id,
                "mode": j + 1,
                "eigenvalue": float(eigenvalue),
                "singular_value": float(np.sqrt(eigenvalue)),
                "information_fraction": float(fractions[j]) if total > 0 else np.nan,
            }
            row.update(dict(zip(loading_columns, vectors[:, j])))
            modes.append(row)
    mode_columns = [
        "sample_id", "mode", "eigenvalue", "singular_value", "information_fraction",
        *loading_columns,
    ]
    return InformationSpectrumResult(pd.DataFrame(summaries), pd.DataFrame(modes, columns=mode_columns))


def project_activity_modes(activity_scores: pd.DataFrame, mode_loadings: pd.DataFrame) -> pd.DataFrame:
    """Project sample-by-kinase activity scores onto fixed activity modes.

    ``mode_loadings`` has one row per mode and one column per kinase. The
    returned matrix has samples as rows and modes as columns.
    """
    if not isinstance(activity_scores, pd.DataFrame) or not isinstance(mode_loadings, pd.DataFrame):
        raise ValueError("activity_scores and mode_loadings must be DataFrames")
    kinases = _ids(mode_loadings.columns, "mode-loading kinase")
    if len(set(kinases)) != len(kinases) or not set(kinases).issubset(activity_scores.columns):
        raise ValueError("mode-loading kinases must be unique columns in activity_scores")
    scores = activity_scores.loc[:, kinases].apply(pd.to_numeric, errors="raise")
    loadings = mode_loadings.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(scores.to_numpy(dtype=float)).all() or not np.isfinite(loadings.to_numpy(dtype=float)).all():
        raise ValueError("activity scores and mode loadings must be finite")
    values = scores.to_numpy(dtype=float) @ loadings.to_numpy(dtype=float).T
    return pd.DataFrame(values, index=activity_scores.index, columns=mode_loadings.index)
