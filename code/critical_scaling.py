"""Bulk-critical scaling calculation used in the manuscript figures."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

NU = 0.630


def _jost_solution(u: float | np.ndarray, beta: float) -> float | np.ndarray:
    tanh_u = np.tanh(u)
    polynomial = (
        (beta**2 - 1.0) / 3.0
        + beta * tanh_u
        + tanh_u**2
    )
    return np.exp(-beta * u) * polynomial


def _jost_derivative(
    u: float | np.ndarray,
    beta: float,
) -> float | np.ndarray:
    tanh_u = np.tanh(u)
    sech_squared = 1.0 - tanh_u**2
    polynomial = (
        (beta**2 - 1.0) / 3.0
        + beta * tanh_u
        + tanh_u**2
    )
    return np.exp(-beta * u) * (
        -beta * polynomial + (beta + 2.0 * tanh_u) * sech_squared
    )


def gain_k(
    reduced_temperature: float,
    *,
    self_similar: bool = True,
    wall_distance: float = np.sqrt(2.0),
    zeta: float = 1.0,
    film_depth: float = 1.0,
    q0: float = 2.0 * np.pi / 64.0,
) -> tuple[float, float]:
    """Return the rectification gain and wall-response amplitude."""
    t = reduced_temperature
    xi = t ** (-NU)
    kappa = t**NU
    gamma_t = -0.1 * t ** (2.0 * NU - 1.0)
    wall_coupling = 0.5
    q = q0 / xi if self_similar else q0
    beta = np.sqrt(4.0 + 2.0 * (xi * q) ** 2)
    sqrt2_xi = np.sqrt(2.0) * xi
    lower = -wall_distance

    amplitude = 1.0 / (
        -kappa * _jost_derivative(lower, beta) / sqrt2_xi
        + wall_coupling * _jost_solution(lower, beta)
    )
    integral, _ = quad(
        lambda u: (
            (1.0 / np.cosh(u) ** 2)
            * _jost_derivative(u, beta)
            * (1.0 + np.tanh(u))
            / 2.0
        ),
        lower,
        lower + 60.0,
        limit=400,
    )
    overlap = amplitude * integral / sqrt2_xi
    gain = (
        -gamma_t
        * (3.0 * xi / (2.0 * np.sqrt(2.0)))
        * q
        * overlap
        / (zeta * film_depth)
    )
    return float(gain), float(amplitude)
