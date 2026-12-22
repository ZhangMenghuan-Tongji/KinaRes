# KinaRes

**Resolution-aware analysis of kinase activity inference from phosphoproteomics**

KinaRes evaluates the structural support for kinase activity estimates from a kinase–substrate network and the phosphosites observed in an experiment. The structural calculations use phosphosite coverage, not phosphorylation-response values.

The package provides three analyses:

1. **Pairwise structural resolution** — identifies each kinase's most similar eligible competitor and calculates $R=1-C_{\max}$.
2. **Activity-mode information spectra** — decomposes an experiment-specific kinase–substrate information matrix into orthogonal activity modes.
3. **Information-guided site selection** — uses greedy E-optimal design to identify candidate phosphosites that improve the weakest structural direction.

KinaRes does not estimate kinase activity. It implements the three structural analyses described in the associated manuscript. Benchmark curation, target-recovery statistics, masking experiments and CPTAC dropout analyses are not part of this software package.

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/ZhangMenghuan-Tongji/KinaRes.git
cd KinaRes
python -m pip install .
kinares --help
```

The core dependencies are NumPy, pandas and SciPy.

## Quick start

### 1. Pairwise structural resolution

```bash
kinares resolution \
  --network examples/kinase_substrate.csv \
  --matrix examples/phosphosites.csv \
  --pairwise \
  --out results_resolution
```

The network is an edge list with `kinase` and `site` columns. The quantitative matrix contains a `site` column and one column per sample. A finite value, including zero, denotes an observed site; blank entries and common missing-value tokens denote an unobserved site. Quantitative values are used only to determine coverage.

A long observed-site table can be supplied instead:

```bash
kinares resolution \
  --network examples/kinase_substrate.csv \
  --sites examples/observed_sites.csv \
  --out results_resolution_long
```

Main outputs are:

| File | Description |
| :--- | :--- |
| `resolution.csv` | Detailed $R$, $C_{\max}$, closest competitor, counts and status |
| `resolution_matrix.csv` | Sample-by-kinase matrix of $R$ |
| `substrate_count_matrix.csv` | Observed substrate counts |
| `sample_summary.csv` | Coverage and matching summary |
| `pairwise_cosine.csv` | Optional eligible pairwise cosines |
| `run_metadata.json` | Parameters, input hashes and software versions |

### 2. Structural information spectrum

```bash
kinares spectrum \
  --network examples/kinase_substrate.csv \
  --matrix examples/phosphosites.csv \
  --kinases K_A,K_B \
  --out results_spectrum
```

This command builds the observed kinase–substrate matrix $W$ for the selected kinases in each sample and eigendecomposes $W^{\mathsf T}W$. It writes:

- `spectrum_summary.csv`: rank, information trace, minimum and maximum eigenvalues, dominant information fraction, participation-ratio effective rank and dominant-mode alignment with the equal-weight common direction.
- `activity_modes.csv`: eigenvalues, singular values, information fractions and kinase loadings for every mode.

By default, every selected kinase must have at least five observed substrates. Change this threshold with `--min-substrates`. Samples below the threshold remain in `spectrum_summary.csv` with `included=False` and do not appear in `activity_modes.csv`. Near-zero eigenvalues are handled with the same numerical tolerance used in the manuscript analyses.

Eigenvector signs are oriented deterministically for reproducible output. Their biological interpretation remains conditional on the supplied network and observed sites.

### 3. Greedy E-optimal site selection

```bash
kinares design \
  --observed-network examples/kinase_substrate.csv \
  --candidate-network examples/candidate_sites.csv \
  --observed-sites examples/design_observed_sites.csv \
  --kinases K_A,K_B \
  --budget 3 \
  --out results_design
```

The observed network defines the current information matrix. The candidate network defines the kinase-membership vector of each potential additional site. At each step, KinaRes selects the site that maximizes the minimum eigenvalue of the updated information matrix. Phosphorylation responses are not used.

The selection table reports the chosen site, kinase membership, minimum-eigenvalue gain and change in worst-pair structural resolution. Sites with the same kinase-membership pattern are structurally equivalent. When several patterns are within $10^{-12}$ of the best minimum eigenvalue, KinaRes selects the first pattern in lexicographic order and then the first unused site identifier within that pattern.

### Worked example

`examples/minimal_two_kinase/run_example.py` applies all three analyses to a small two-kinase system and compares the results with the expected outputs included in the repository:

```bash
python examples/minimal_two_kinase/run_example.py --check
```

The two kinases share four sites and each has one kinase-specific site. This gives $R=0.2$, information eigenvalues of 9 and 1, and a dominant information fraction of 0.9. The design step shows how kinase-specific candidates increase the minimum eigenvalue.

## Input conventions

- Identifiers are case-sensitive and surrounding whitespace is removed.
- The network and observation files must use the same phosphosite identifier system, for example `P12345_S10`.
- Duplicate network edges are counted once.
- Duplicate phosphosite rows in a quantitative matrix are collapsed by logical OR.
- Numeric infinity and unexpected nonnumeric values are rejected.
- CSV, TSV and optionally gzip-compressed tables are supported.
- KinaRes does not perform sequence, isoform or residue-coordinate mapping.

Alternative network column names can be specified with `--kinase-column` and `--substrate-column`.

## Mathematical definitions

For sample-specific observed substrate sets $S_i$ and $S_j$,

```math
C_{ij}=\frac{|S_i\cap S_j|}{\sqrt{|S_i|}\sqrt{|S_j|}}.
```

For kinase $i$, among kinases meeting the minimum observed-substrate requirement,

```math
R_i=1-\max_{j\ne i}C_{ij}.
```

For a selected group of kinases, the information matrix is

```math
G=W^{\mathsf T}W=V\Lambda V^{\mathsf T}.
```

Columns of $V$ define orthogonal activity modes, and the eigenvalues in $\Lambda$ quantify structural information along those modes. Under an equal-variance linear model, the least-squares variance of an estimable mode is proportional to the inverse of its positive eigenvalue.

## Interpretation and limitations

- $R$ is a pairwise structural diagnostic, not a probability, activity value or accuracy measure.
- Pairwise resolution does not establish joint identifiability in a multikinase system.
- Information spectra are conditional on the selected kinase group and the binary network.
- Structural resolution depends on network completeness, phosphosite mapping and observed coverage.
- E-optimal selection improves structural information under the supplied membership model; it does not guarantee an informative biological response or greater activity-score separation.
- Undefined scores are exported as blank values, not as zero or one.

## Python API

```python
import pandas as pd
from kinares import (
    calculate_resolution,
    information_spectrum,
    observations_from_matrix,
)

network = pd.read_csv("examples/kinase_substrate.csv", dtype=str)
matrix = pd.read_csv("examples/phosphosites.csv", index_col="site")
observations = observations_from_matrix(matrix)

resolution = calculate_resolution(
    network, observations, min_substrates=5, include_pairs=True
)
spectrum = information_spectrum(
    network, observations, ["K_A", "K_B"], min_substrates=5
)
```

The API also provides `greedy_e_optimal_design()`, `project_activity_modes()` and `signature_matrix()`.

## Validation

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions tests Python 3.10, 3.12 and 3.13. Synthetic examples are included; third-party kinase–substrate resources and phosphoproteomic datasets are not redistributed.

## Associated manuscript

*Defining the resolution limits of kinase activity inference from phosphoproteomics.*

Publication details and a formal citation will be added when available.

## License

KinaRes is released under the [MIT License](LICENSE).
