# Minimal two-kinase example

This example runs all three KinaRes analyses on a small binary kinase–substrate system.

- `K_A` and `K_B` each have five observed substrates.
- Four substrates are shared and one is kinase-specific for each kinase.
- Their cosine similarity is 0.8, so pairwise structural resolution is 0.2.
- The information matrix is `[[5, 4], [4, 5]]`, with eigenvalues 9 and 1.
- Candidate sites include one site specific to each kinase and one shared site.

After installing KinaRes, run:

```bash
python examples/minimal_two_kinase/run_example.py --check
```

The script writes the results to `examples/minimal_two_kinase/results/` and compares the three main output tables with the files in `expected/`.
