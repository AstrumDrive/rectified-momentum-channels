"""Linearized phase-field response and Darcy-Brinkman drift calculation."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

A = 1.0
KAPPA = 1.0
XI = 1.0
WALL_COUPLING = 0.5
INTERFACE_POSITION = 2.0
LX = 20.0
LY = 64.0
Q = 2.0 * np.pi / LY
GAMMA_T = -0.1
ZETA = 0.2


def _grid(nx: int, ny: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, LX, nx)
    dx = x[1] - x[0]
    y = np.arange(ny) * LY / ny
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=LY / ny)
    return x, dx, y, ky


def eta_response(
    eps_h: float,
    nx: int,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Return the linear wall-induced response of the diffuse interface."""
    x = np.linspace(0.0, LX, nx)
    dx = x[1] - x[0]
    phi0 = np.tanh((x - INTERFACE_POSITION) / (np.sqrt(2.0) * XI))
    coefficient = A * (3.0 * phi0**2 - 1.0) + KAPPA * Q**2

    banded = np.zeros((3, nx))
    banded[0, 1:] = -KAPPA / dx**2
    banded[2, :-1] = -KAPPA / dx**2
    banded[1, :] = coefficient + 2.0 * KAPPA / dx**2
    rhs = np.zeros(nx)

    banded[1, 0] = (
        coefficient[0]
        + 2.0 * KAPPA / dx**2
        + 2.0 * WALL_COUPLING / dx
    )
    banded[0, 1] = -2.0 * KAPPA / dx**2
    rhs[0] = 2.0 * eps_h / dx
    banded[1, -1] = 1.0
    banded[2, -2] = 0.0

    return x, dx, phi0, solve_banded((1, 1), banded, rhs)


def darcy_flow(
    fx: np.ndarray,
    fy: np.ndarray,
    dx: float,
    ky: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve zeta*u = f-grad(p), div(u)=0 with wall-normal Neumann data."""
    nx, ny = fx.shape
    divergence = np.gradient(fx, dx, axis=0)
    divergence += np.fft.ifft(
        1j * ky[None, :] * np.fft.fft(fy, axis=1),
        axis=1,
    ).real
    rhs_hat = np.fft.fft(divergence, axis=1)
    fx_hat = np.fft.fft(fx, axis=1)
    p_hat = np.zeros((nx, ny), dtype=complex)

    for mode, wave_number in enumerate(ky):
        banded = np.zeros((3, nx), dtype=complex)
        banded[0, 1:] = 1.0 / dx**2
        banded[2, :-1] = 1.0 / dx**2
        banded[1, :] = -2.0 / dx**2 - wave_number**2
        rhs = rhs_hat[:, mode].copy()

        banded[1, 0] = -2.0 / dx**2 - wave_number**2
        banded[0, 1] = 2.0 / dx**2
        rhs[0] = rhs_hat[0, mode] + 2.0 * fx_hat[0, mode] / dx

        banded[1, -1] = -2.0 / dx**2 - wave_number**2
        banded[2, -2] = 2.0 / dx**2
        rhs[-1] = rhs_hat[-1, mode] - 2.0 * fx_hat[-1, mode] / dx

        if abs(wave_number) < 1e-14:
            banded[1, 0] = 1.0
            banded[0, 1] = 0.0
            rhs[0] = 0.0

        p_hat[:, mode] = solve_banded((1, 1), banded, rhs)

    pressure = np.fft.ifft(p_hat, axis=1).real
    pressure_x = np.gradient(pressure, dx, axis=0)
    pressure_y = np.fft.ifft(
        1j * ky[None, :] * np.fft.fft(pressure, axis=1),
        axis=1,
    ).real
    return (fx - pressure_x) / ZETA, (fy - pressure_y) / ZETA, pressure


def build_field_and_force(
    eps_h: float,
    theta: float,
    phase: float,
    nx: int = 401,
    ny: int = 128,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the diffuse interface and its tangential Marangoni force."""
    x, dx, phi0, eta = eta_response(eps_h, nx)
    _, _, y, ky = _grid(nx, ny)
    phi = phi0[:, None] + eta[:, None] * np.sin(Q * y + phase)[None, :]
    phi_x = np.gradient(phi, dx, axis=0)
    phi_y = np.fft.ifft(
        1j * ky[None, :] * np.fft.fft(phi, axis=1),
        axis=1,
    ).real
    interface_delta = (
        3.0 * XI / (2.0 * np.sqrt(2.0)) * (phi_x**2 + phi_y**2)
    )
    temperature_y = Q * theta * np.cos(Q * y)
    fx = np.zeros_like(phi)
    fy = GAMMA_T * temperature_y[None, :] * interface_delta
    return x, dx, ky, phi, fx, fy


def drift_velocity(
    eps_h: float,
    theta: float,
    phase: float,
    nx: int = 401,
    ny: int = 128,
) -> tuple[float, dict[str, np.ndarray | float]]:
    """Return the liquid-weighted mean tangential velocity."""
    x, dx, ky, phi, fx, fy = build_field_and_force(
        eps_h,
        theta,
        phase,
        nx,
        ny,
    )
    ux, uy, pressure = darcy_flow(fx, fy, dx, ky)
    liquid_fraction = (1.0 + phi) / 2.0
    velocity = float(np.sum(liquid_fraction * uy) / np.sum(liquid_fraction))
    fields: dict[str, np.ndarray | float] = {
        "x": x,
        "dx": dx,
        "ky": ky,
        "phi": phi,
        "fx": fx,
        "fy": fy,
        "ux": ux,
        "uy": uy,
        "pressure": pressure,
    }
    return velocity, fields
