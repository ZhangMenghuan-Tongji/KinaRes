"""Binary observed kinase-substrate signatures and pairwise structural resolution.

The definition and numerical convention used by KinaRes are:
cosine = shared / (sqrt(n_i) * sqrt(n_j)), R_i = 1 - max_{j != i} cosine
over kinases with at least min_substrates observed substrates.
"""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
import pandas as pd
from scipy import sparse

TIE_TOLERANCE = 1e-12
DETAIL_COLUMNS = [
    "sample_id", "kinase", "n_substrates", "nearest_competitor",
    "n_competitor_substrates", "n_shared", "Cmax", "R",
    "n_tied_competitors", "status",
]
PAIR_COLUMNS = ["sample_id", "kinase1", "kinase2", "n_substrates_1", "n_substrates_2", "n_shared", "cosine"]
MISSING_VALUES = {"", "na", "nan", "n/a", "null", "none", "."}


@dataclass
class ResolutionResult:
    """Long table, sample-by-kinase R/count matrices, QC, and optional pair table."""
    resolution: pd.DataFrame
    resolution_matrix: pd.DataFrame
    substrate_count_matrix: pd.DataFrame
    sample_summary: pd.DataFrame
    pairwise: pd.DataFrame | None
    n_unique_network_edges: int


def _ids(values, label):
    """Keep case and leading zeros; reject missing or empty identifiers."""
    s = pd.Series(values, dtype="object")
    if s.isna().any():
        raise ValueError(f"{label} contains missing identifiers")
    s = s.map(lambda x: str(x).strip())
    if s.eq("").any():
        raise ValueError(f"{label} contains empty identifiers")
    return s.tolist()


def observations_from_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Convert a site-indexed quantitative matrix to a Boolean observation mask.

    Finite values, including numeric zero, count as observations; missing values
    do not. Non-numeric tokens other than the documented missing tokens and
    infinities are rejected. Duplicate site rows are collapsed by logical OR.
    """
    if not isinstance(matrix, pd.DataFrame) or matrix.shape[1] == 0:
        raise ValueError("matrix must be a DataFrame with at least one sample column")
    sites = _ids(matrix.index, "phosphosite index")
    samples = _ids(matrix.columns, "sample columns")
    if len(set(samples)) != len(samples):
        raise ValueError("sample column identifiers must be unique")
    result = np.empty(matrix.shape, dtype=bool)
    for i in range(matrix.shape[1]):
        v = matrix.iloc[:, i]
        if pd.api.types.is_bool_dtype(v.dtype) or any(isinstance(x, (bool, np.bool_)) for x in v):
            raise ValueError(f"sample {samples[i]!r} contains Boolean values; use a numeric matrix or pass a Boolean observation mask directly")
        stripped = v.astype("string").str.strip()
        missing = v.isna() | stripped.str.lower().isin(MISSING_VALUES).fillna(False)
        numeric = pd.to_numeric(v.mask(missing), errors="coerce")
        if (numeric.isna() & ~missing).any():
            bad = str(v[numeric.isna() & ~missing].iloc[0])
            raise ValueError(f"sample {samples[i]!r} contains non-numeric value {bad!r}")
        if np.iscomplexobj(numeric):
            raise ValueError(f"sample {samples[i]!r} contains complex values; expected real numeric measurements")
        arr = numeric.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(arr).any():
            raise ValueError(f"sample {samples[i]!r} contains infinity; replace it with a missing value explicitly")
        result[:, i] = np.isfinite(arr)
    obs = pd.DataFrame(result, index=pd.Index(sites, name="site"), columns=samples)
    return obs.groupby(level=0, sort=False).any() if obs.index.has_duplicates else obs


def observations_from_sites(sites: pd.DataFrame, *, site_column="site", sample_column="sample_id") -> pd.DataFrame:
    """Convert a site list or long sample/site table into a Boolean mask.

    If sample_column is absent, use a single sample called sample_1.
    Empty input lists are rejected; use an all-missing wide matrix to represent
    a sample with no observed sites.
    """
    if site_column not in sites:
        raise ValueError(f"site table must contain column {site_column!r}")
    if not len(sites):
        raise ValueError("site table has no observations")
    site_ids = _ids(sites[site_column], "site list")
    sample_ids = _ids(sites[sample_column], "sample list") if sample_column in sites else ["sample_1"] * len(sites)
    unique_sites = list(dict.fromkeys(site_ids))
    unique_samples = list(dict.fromkeys(sample_ids))
    si = {s: i for i, s in enumerate(unique_sites)}
    ti = {s: i for i, s in enumerate(unique_samples)}
    mask = np.zeros((len(unique_sites), len(unique_samples)), dtype=bool)
    mask[[si[s] for s in site_ids], [ti[s] for s in sample_ids]] = True
    return pd.DataFrame(mask, index=pd.Index(unique_sites, name="site"), columns=unique_samples)


def signature_matrix(network: pd.DataFrame, observed_sites, kinases, *,
                     kinase_column: str = "kinase", substrate_column: str = "site") -> pd.DataFrame:
    """Build a binary observed site-by-kinase signature matrix.

    Rows are observed sites annotated to at least one selected kinase. Columns
    follow the user-supplied kinase order. Duplicate network edges and repeated
    observed-site identifiers are collapsed.
    """
    if kinase_column == substrate_column or not {kinase_column, substrate_column}.issubset(network.columns):
        raise ValueError("network must contain distinct kinase and substrate columns")
    selected = _ids(kinases, "selected kinase")
    if not selected:
        raise ValueError("at least one kinase must be selected")
    if len(set(selected)) != len(selected):
        raise ValueError("selected kinase identifiers must be unique")
    sites = list(dict.fromkeys(_ids(observed_sites, "observed site")))
    edges = pd.DataFrame({
        "kinase": _ids(network[kinase_column], "network kinase"),
        "site": _ids(network[substrate_column], "network substrate"),
    }).drop_duplicates()
    edges = edges[edges.kinase.isin(selected) & edges.site.isin(sites)]
    relevant_sites = [site for site in sites if site in set(edges.site)]
    matrix = pd.DataFrame(0, index=pd.Index(relevant_sites, name="site"), columns=selected, dtype=np.int8)
    if len(edges):
        row = {site: i for i, site in enumerate(relevant_sites)}
        col = {kinase: i for i, kinase in enumerate(selected)}
        matrix.values[[row[x] for x in edges.site], [col[x] for x in edges.kinase]] = 1
    return matrix


def calculate_resolution(network: pd.DataFrame, observations: pd.DataFrame, *,
                         min_substrates: int = 5, include_pairs: bool = False,
                         kinase_column: str = "kinase", substrate_column: str = "site") -> ResolutionResult:
    """Calculate sample-specific R using binary kinase-substrate membership.

    network: edge table (kinase, site); duplicate edges removed.
    observations: site-indexed Boolean matrix (True means observed), as returned
        by observations_from_matrix() or observations_from_sites().
    min_substrates: inclusive minimum observed substrates for focal AND competing
        kinases. If fewer than two kinases qualify, R is undefined (NaN).
    include_pairs: include all co-evaluable unordered pairs for each sample.
    A deterministic representative of exact cosine maxima uses sorted kinase IDs;
    n_tied_competitors counts maxima within the manuscript's 1e-12 tolerance.
    """
    if not isinstance(min_substrates, Integral) or isinstance(min_substrates, bool) or min_substrates < 1:
        raise ValueError("min_substrates must be a positive integer")
    if kinase_column == substrate_column or not {kinase_column, substrate_column}.issubset(network.columns):
        raise ValueError("network must contain distinct kinase and substrate columns")
    if not len(network):
        raise ValueError("network contains no edges")
    edges = pd.DataFrame({
        "kinase": _ids(network[kinase_column], "network kinase"),
        "site": _ids(network[substrate_column], "network substrate"),
    }).drop_duplicates()
    if not isinstance(observations, pd.DataFrame) or observations.shape[1] == 0:
        raise ValueError("observations must be a Boolean DataFrame with at least one sample column")
    if not all(pd.api.types.is_bool_dtype(t) for t in observations.dtypes) or observations.isna().any().any():
        raise ValueError("observations must be Boolean without missing values; use observations_from_matrix()")
    obs = observations.copy()
    obs.index = pd.Index(_ids(obs.index, "observation site"), name="site")
    obs.columns = _ids(obs.columns, "sample columns")
    if obs.columns.has_duplicates:
        raise ValueError("sample column identifiers must be unique")
    if obs.index.has_duplicates:
        obs = obs.groupby(level=0, sort=False).any()
    kinases = sorted(edges.kinase.unique())
    sites = sorted(set(obs.index) & set(edges.site))
    ki = {k: i for i, k in enumerate(kinases)}
    si = {s: i for i, s in enumerate(sites)}
    relevant = edges[edges.site.isin(si)]
    # Float64 and square-root outer-product convention match the paper.
    w = sparse.csr_matrix((np.ones(len(relevant), dtype=np.float64),
                           (relevant.site.map(si).to_numpy(dtype=int), relevant.kinase.map(ki).to_numpy(dtype=int))),
                          shape=(len(sites), len(kinases)))
    observed = obs.loc[sites].to_numpy(dtype=bool)
    all_observed = obs.sum(axis=0).to_numpy(dtype=int)
    scores = np.full((obs.shape[1], len(kinases)), np.nan)
    counts_matrix = np.zeros(scores.shape, dtype=int)
    details, pairs, summaries = [], [], []
    for t, sample_id in enumerate(obs.columns):
        mask = observed[:, t]
        ws = w[mask]
        gram = (ws.T @ ws).toarray()
        counts = gram.diagonal().astype(int)
        counts_matrix[t] = counts
        eligible = np.flatnonzero(counts >= min_substrates)
        summaries.append({
            "sample_id": sample_id,
            "n_observed_sites": int(all_observed[t]),
            "n_observed_network_sites": int(mask.sum()),
            "n_unmatched_observed_sites": int(all_observed[t] - mask.sum()),
            "n_eligible_kinases": int(len(eligible)),
            "n_evaluable_scores": int(len(eligible)) if len(eligible) >= 2 else 0,
        })
        best = {}
        if len(eligible) >= 2:
            norms = np.sqrt(counts.astype(float))
            denom = np.outer(norms, norms)
            cos = np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)
            cos = np.clip(cos, 0, 1)
            np.fill_diagonal(cos, np.nan)
            c = cos[np.ix_(eligible, eligible)]
            for i, j in enumerate(eligible):
                jj = eligible[np.nanargmax(c[i])]
                cm = float(cos[j, jj])
                scores[t, j] = 1 - cm
                best[j] = (jj, cm, int(np.sum(np.abs(c[i] - cm) <= TIE_TOLERANCE)))
            if include_pairs:
                for a, b in zip(*np.triu_indices(len(eligible), 1)):
                    i, j = eligible[a], eligible[b]
                    pairs.append((sample_id, kinases[i], kinases[j], int(counts[i]), int(counts[j]),
                                  int(gram[i, j]), float(cos[i, j])))
        for j, kinase in enumerate(kinases):
            n = int(counts[j])
            if j in best:
                jj, cm, nt = best[j]
                details.append((sample_id, kinase, n, kinases[jj], int(counts[jj]), int(gram[j, jj]),
                                cm, 1-cm, nt, "ok"))
            else:
                status = "insufficient_substrates" if n < min_substrates else "no_evaluable_competitor"
                details.append((sample_id, kinase, n, None, None, None, np.nan, np.nan, None, status))
    idx = pd.Index(obs.columns, name="sample_id")
    detail = pd.DataFrame(details, columns=DETAIL_COLUMNS)
    for col in ["n_competitor_substrates", "n_shared", "n_tied_competitors"]:
        detail[col] = detail[col].astype("Int64")
    return ResolutionResult(
        resolution=detail,
        resolution_matrix=pd.DataFrame(scores, index=idx, columns=kinases),
        substrate_count_matrix=pd.DataFrame(counts_matrix, index=idx, columns=kinases),
        sample_summary=pd.DataFrame(summaries),
        pairwise=pd.DataFrame(pairs, columns=PAIR_COLUMNS) if include_pairs else None,
        n_unique_network_edges=len(edges),
    )
