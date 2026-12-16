Interfacial rectification near wetting transitions
Version 2.0.0

Use Python 3.12 or 3.13 in a fresh environment with assertions enabled.
From the directory containing this file run

python -m pip install -r requirements.txt
python reproduce.py --output ../fresh

The full run solves the stationary, wetting transport and thermocapillary
problems from the model parameters. Allow several CPU cores. For a shorter
run using the three archived JSON data sets, use

python reproduce.py --from-data --output ../from-data

Each run requires a new output directory. Both routes calculate the wall
profiles and their stability, integrate the two-layer flux, reconstruct
the fields and run the mathematical checks. Reported values are compared
at the precision of the supplied tables. The arrays in outputs/fields.npz
are checked with absolute tolerance 1e-11 and relative tolerance 1e-8.
PDF metadata and font embedding can vary with the plotting environment.

The two tables in source contain the numerical values used in the text.
The eight figures in source/figs, in article order, are fig3_driftlaw,
film_fields, thermocapillary, wetting_transport, fig2_ranking, validation,
fig5_transverse and fig4_noise. The three schematics are setup, drag_wetting
and transverse_geometry. In fields.npz, phi is the order parameter, X the
interface position, T the imposed temperature field, ux and uy the velocity
components and U the mean drift. The coordinates include y_face for face
values. The field calculation uses reduced units.

In outputs/film_checks.json the two profiles refer to spatially uniform
wall affinity. The eigenvalues allow variations of the liquid content.
The pentane speeds are in m/s for 64, 256 and 4096 periodic samples.
The calculation assumes a prescribed film thickness and zero mean pressure
gradient in each layer. It gives a model estimate, not a measurement.
