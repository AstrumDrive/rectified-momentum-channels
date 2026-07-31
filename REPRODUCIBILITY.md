# Reproducibility map

## Manuscript figures

Run:

```bash
python code/make_figures.py --out figures
```

The command creates:

| Manuscript item | Generated file | Calculation |
| --- | --- | --- |
| Figure 1 | `figures/fig3_driftlaw.pdf` | Phase law, thermal linearity, heterogeneity correction |
| Figure 2 | `figures/fig5_transverse.pdf` | Chiral selection and even phase law |
| Figure 3 | `figures/fig2_ranking.pdf` | Spinodal, critical-wetting, bulk-critical, and van der Waals ranking |
| Figure 4 | `figures/fig4_noise.pdf` | Kramers scaling, noise-enabled drift, and thermal cap |

The historical filenames are retained to match the manuscript source.

## Numerical consistency table

Run:

```bash
python code/run_numerical_checks.py --mode full --out results/full
```

The five calculations are:

1. Drift law and symmetry nulls.
2. Finite spinodal operating optimum.
3. Mechanical input-dissipation closure.
4. Three-dimensional chiral sign rules.
5. Grid refinement and budget convergence.

The consolidated output is `results/full/summary.json`. Reference values are
stored in `reference_results/published_full_summary.json`.

## Expected tolerances

- Drift-law fit: `R^2 > 0.999999`.
- Absolute prediction error: below `1e-12`.
- Zero-heterogeneity and zero-temperature nulls: below `1e-12`.
- Full-resolution budget residual: below `1e-10`.
- Chiral angle: `tan(theta) = 0.25` within `1e-12`.
- Balanced and one-dimensional transverse nulls: below `1e-12`.

Residuals near machine precision are not expected to be bitwise identical
across platforms.
