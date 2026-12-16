# Interfacial Rectification Near Wetting Transitions: Numerical Code and Data

Stationary film profiles, stability, wetting transport, thermocapillary benchmarks and two-layer mobility for pentane on water. Includes the numerical fields and generators for eight figures and three schematics.

## Version 2.0.0

[Zenodo collection](https://doi.org/10.5281/zenodo.21711828)

Use the [reproduction package](reproduction/README.txt) for the current results.
From the repository root in a fresh Python environment run

    cd reproduction
    python -m pip install -r requirements.txt
    python reproduce.py --output ../fresh

To use the archived numerical campaigns, run
`python reproduce.py --from-data --output ../from-data` instead.
The driver requires a new destination directory.

## Original release

The top-level code, tests, requirements and reference results outside
`reproduction/` support the [original release](https://doi.org/10.5281/zenodo.21711829).
See [the original instructions](REPRODUCIBILITY.md) for those calculations.
