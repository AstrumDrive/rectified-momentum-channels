# Rectified Momentum Channels

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21711829.svg)](https://doi.org/10.5281/zenodo.21711829)

Minimal reproducibility code for:

> **Covariance-Driven Momentum Rectification at Liquid-Vapor Interfaces
> Near Wetting Transitions**

The repository contains only the numerical calculations used for the
manuscript figures and consistency table. It does not contain a general CFD
framework, cluster orchestration, remote-access tooling, device models, or
the manuscript source.

## Quick start

Python 3.12 or newer is required.

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the fast numerical checks:

```bash
python code/run_numerical_checks.py --mode smoke --out results/smoke
```

Run the resolution used for the manuscript table:

```bash
python code/run_numerical_checks.py --mode full --out results/full
```

Regenerate the four numerical manuscript figures:

```bash
python code/make_figures.py --out figures
```

Run the tests:

```bash
python -m pytest -q
```

## Contents

- `code/run_numerical_checks.py`: five reduced hydrodynamic calculations.
- `code/make_figures.py`: regenerates the four numerical figures.
- `code/phase_field.py`: linearized phase-field and Darcy flow solver.
- `code/critical_scaling.py`: bulk-critical scaling calculation.
- `reference_results/published_full_summary.json`: reference values reported
  in the manuscript.
- `REPRODUCIBILITY.md`: mapping from manuscript claims to commands and files.

The final digits of floating-point residuals can vary with the NumPy version,
BLAS/LAPACK implementation, and operating system. The physically meaningful
quantities and pass criteria are tolerance based.

## Scope

These calculations test selection rules, bounded gain, mechanical budget
closure, transverse chirality, and grid convergence in reduced models. They
do not model a complete apparatus and do not claim a new microscopic force.

## Citation

Please cite the archived release:

> N. Bolívar, G. Abellán, and I. Vasilev, *Numerical Code for Rectified
> Momentum Channels*, version 1.0.0, Zenodo (2026),
> https://doi.org/10.5281/zenodo.21711829.

Machine-readable metadata are provided in `CITATION.cff`. The concept DOI
for all present and future versions is
https://doi.org/10.5281/zenodo.21711828.

## License

MIT License. See `LICENSE`.
