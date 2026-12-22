# Validation of KinaRes v0.1.0

The repository includes mathematical unit tests, input-validation tests and command-line tests.

The test suite covers:

- pairwise cosine similarity, closest competitors, ties and structural resolution;
- missing values, zeros, duplicate edges, duplicate sites and unmatched identifiers;
- equality of wide-matrix and long-site-list inputs;
- common and contrast information eigenmodes in a two-kinase system;
- the default five-substrate eligibility rule for information spectra;
- rank-deficient identical substrate signatures;
- fixed-mode projection of activity scores;
- greedy E-optimal selection, the manuscript tie rule and its effect on the minimum eigenvalue;
- the worked two-kinase example and its expected outputs;
- all three command-line workflows and output creation.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

The synthetic examples test the numerical implementation. Results from experimental data depend on the supplied network, phosphosite mapping and observed coverage.
