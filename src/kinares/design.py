"""Greedy information-guided phosphosite selection."""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
import pandas as pd

from .core import _ids, signature_matrix


TIE_TOLERANCE = 1e-12


@dataclass
class DesignResult:
    """Selected phosphosites and initial/final information matrices."""
    selection: pd.DataFrame
    initial_information: pd.DataFrame
    final_information: pd.DataFrame


def _eigenvalues(gram: np.ndarray, n_rows: int) -> np.ndarray:
    """Return the information spectrum using the manuscript tolerance."""
    values = np.linalg.eigvalsh(gram)
    largest = max(float(values[-1]), 0.0)
    tolerance = np.finfo(float).eps * max(n_rows, gram.shape[-1]) * largest
    if np.any(values < -tolerance):
        raise ValueError("information matrix has a negative eigenvalue beyond tolerance")
    return np.where(values > tolerance, values, 0.0)


def _worst_pair_resolution(signatures: np.ndarray) -> float:
    counts = np.square(signatures).sum(axis=0).astype(float)
    eligible = np.flatnonzero(counts > 0)
    if len(eligible) < 2:
        return np.nan
    gram = signatures.T @ signatures
    denominator = np.sqrt(np.outer(counts, counts))
    cosine = np.divide(gram, denominator, out=np.zeros_like(gram, dtype=float), where=denominator > 0)
    cosine = np.clip(cosine, 0, 1)
    pair_values = cosine[np.ix_(eligible, eligible)][np.triu_indices(len(eligible), 1)]
    return float(1 - pair_values.max())


def greedy_e_optimal_design(observed_network: pd.DataFrame, candidate_network: pd.DataFrame,
                            observed_sites, kinases, budget: int, *,
                            kinase_column: str = "kinase", substrate_column: str = "site") -> DesignResult:
    """Select candidate sites by greedy E-optimal design.

    At each step, the kinase-membership pattern that maximizes the raw minimum
    eigenvalue of the updated information matrix is selected. Patterns within
    1e-12 of the optimum are tied; the lexicographically first tied pattern is
    selected, followed by the lexicographically first unused site carrying that
    pattern. Phosphorylation-response values are not used.
    """
    if not isinstance(budget, Integral) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be a positive integer")
    selected_kinases = _ids(kinases, "selected kinase")
    if len(selected_kinases) < 2 or len(set(selected_kinases)) != len(selected_kinases):
        raise ValueError("design requires at least two unique kinases")
    observed = list(dict.fromkeys(_ids(observed_sites, "observed site")))
    current = signature_matrix(observed_network, observed, selected_kinases,
                               kinase_column=kinase_column, substrate_column=substrate_column)
    current_values = current.to_numpy(dtype=float)
    gram = current_values.T @ current_values
    initial = pd.DataFrame(gram, index=selected_kinases, columns=selected_kinases)

    if kinase_column == substrate_column or not {kinase_column, substrate_column}.issubset(candidate_network.columns):
        raise ValueError("candidate network must contain distinct kinase and substrate columns")
    candidates = pd.DataFrame({
        "kinase": _ids(candidate_network[kinase_column], "candidate kinase"),
        "site": _ids(candidate_network[substrate_column], "candidate substrate"),
    }).drop_duplicates()
    candidates = candidates[candidates.kinase.isin(selected_kinases) & ~candidates.site.isin(observed)]
    pattern_sites = {}
    for site, rows in candidates.groupby("site", sort=True):
        vector = np.array([int(kinase in set(rows.kinase)) for kinase in selected_kinases], dtype=float)
        if vector.any():
            pattern_sites.setdefault(tuple(vector.astype(int)), []).append(site)
    for sites in pattern_sites.values():
        sites.sort()
    if not pattern_sites:
        raise ValueError("no unobserved candidate sites map to the selected kinases")

    records = []
    n_candidates = sum(len(sites) for sites in pattern_sites.values())
    for step in range(1, min(budget, n_candidates) + 1):
        before_values = _eigenvalues(gram, len(current_values))
        before_resolution = _worst_pair_resolution(current_values)
        proposals = []
        for pattern in sorted(pattern_sites):
            if not pattern_sites[pattern]:
                continue
            vector = np.asarray(pattern, dtype=float)
            proposed = gram + np.outer(vector, vector)
            raw_objective = float(np.linalg.eigvalsh(proposed)[0])
            proposals.append((pattern, vector, proposed, raw_objective))
        best_raw = max(item[3] for item in proposals)
        tied = [item for item in proposals if item[3] >= best_raw - TIE_TOLERANCE]
        best_pattern, best_vector, best_gram, raw_objective = tied[0]
        best_site = pattern_sites[best_pattern].pop(0)
        best_values = _eigenvalues(best_gram, len(current_values) + 1)
        current_values = np.vstack([current_values, best_vector])
        after_resolution = _worst_pair_resolution(current_values)
        records.append({
            "step": step,
            "site": best_site,
            "membership": ";".join(k for k, value in zip(selected_kinases, best_vector) if value),
            "membership_pattern": "".join(str(value) for value in best_pattern),
            "n_tied_patterns": len(tied),
            "raw_objective": raw_objective,
            "minimum_eigenvalue_before": float(before_values[0]),
            "minimum_eigenvalue_after": float(best_values[0]),
            "minimum_eigenvalue_gain": float(best_values[0] - before_values[0]),
            "worst_pair_resolution_before": before_resolution,
            "worst_pair_resolution_after": after_resolution,
            "worst_pair_resolution_gain": after_resolution - before_resolution,
        })
        gram = best_gram
    final = pd.DataFrame(gram, index=selected_kinases, columns=selected_kinases)
    return DesignResult(pd.DataFrame(records), initial, final)
