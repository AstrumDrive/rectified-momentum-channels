#!/usr/bin/env python3
"""
Reduced simulations for the rectified-momentum manuscript.

The script addresses five numerical questions:

1. Drift law and symmetry nulls: V ~ eps_h * Theta * sin(phi).
2. Usable spinodal amplification: finite peak once escape/noise is included.
3. Momentum/energy ledger: Marangoni input equals Brinkman dissipation.
4. 3D/chiral channel: transverse sign rules and balanced-pattern null.
5. Convergence: grid refinement and budget residual decay.

The solver is intentionally conservative and transparent:
- periodic spectral Brinkman/Stokes solve for the fluid velocity;
- diffuse interfacial kernels for Marangoni forcing;
- a stochastic saddle-node normal form for spinodal survival.

It writes CSV and JSON artifacts under the selected output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SimConfig:
    mode: str = "smoke"
    seed: int = 20260716
    Lx: float = 32.0
    Ly: float = 64.0
    eta: float = 1.0
    zeta: float = 0.2
    xi: float = 1.0
    gamma_T: float = -0.1
    eps_h: float = 0.05
    theta: float = 0.05


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def fft_grid(nx: int, ny: int, lx: float, ly: float):
    x = np.arange(nx) * lx / nx
    y = np.arange(ny) * ly / ny
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=ly / ny)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX**2 + KY**2
    return x, y, KX, KY, K2


def spectral_derivatives(field: np.ndarray, KX: np.ndarray, KY: np.ndarray):
    fh = np.fft.fft2(field)
    return (
        np.fft.ifft2(1j * KX * fh).real,
        np.fft.ifft2(1j * KY * fh).real,
    )


def brinkman_solve_periodic(
    fx: np.ndarray,
    fy: np.ndarray,
    lx: float,
    ly: float,
    eta: float,
    zeta: float,
):
    """Solve (zeta - eta Laplacian)u + grad p = f, div u = 0, periodic."""
    nx, ny = fx.shape
    _, _, KX, KY, K2 = fft_grid(nx, ny, lx, ly)
    fxh = np.fft.fft2(fx)
    fyh = np.fft.fft2(fy)
    K2s = K2.copy()
    K2s[0, 0] = 1.0
    kdotf = (KX * fxh + KY * fyh) / K2s
    pfxh = fxh - KX * kdotf
    pfyh = fyh - KY * kdotf
    pfxh[0, 0] = fxh[0, 0]
    pfyh[0, 0] = fyh[0, 0]
    denom = zeta + eta * K2
    uxh = pfxh / denom
    uyh = pfyh / denom
    ux = np.fft.ifft2(uxh).real
    uy = np.fft.ifft2(uyh).real
    return ux, uy, uxh, uyh, KX, KY, K2


def interface_kernel(x: np.ndarray, y: np.ndarray, cfg: SimConfig):
    """Two diffuse interfaces in a periodic channel; normalized numerically."""
    X, _Y = np.meshgrid(x, y, indexing="ij")
    centers = (cfg.Lx / 4.0, 3.0 * cfg.Lx / 4.0)
    width = math.sqrt(2.0) * cfg.xi
    kernel = np.zeros_like(X)
    for xc in centers:
        kernel += (1.0 / np.cosh((X - xc) / width)) ** 4
    # Normalize the x integral of each y-slice to O(1), so changes in resolution
    # do not masquerade as physics.
    dx = cfg.Lx / len(x)
    norm = np.mean(np.sum(kernel, axis=0) * dx)
    return kernel / norm


def drift_case(cfg: SimConfig, n: int, phase: float, eps_h: float | None = None, theta: float | None = None):
    eps = cfg.eps_h if eps_h is None else eps_h
    th = cfg.theta if theta is None else theta
    x, y, _KX, _KY, _K2 = fft_grid(n, n, cfg.Lx, cfg.Ly)
    X, Y = np.meshgrid(x, y, indexing="ij")
    q = 2 * np.pi / cfg.Ly
    delta = interface_kernel(x, y, cfg)
    response = 1.0 + eps * np.sin(q * Y + phase)
    Ty = q * th * np.cos(q * Y)
    fx = np.zeros_like(delta)
    # Standard convention: f = grad_s(gamma) delta
    # = gamma_T grad_s T delta; with gamma_T<0 the traction points cold-ward.
    fy = cfg.gamma_T * Ty * delta * response
    ux, uy, uxh, uyh, KX, KY, K2 = brinkman_solve_periodic(fx, fy, cfg.Lx, cfg.Ly, cfg.eta, cfg.zeta)
    dA = cfg.Lx * cfg.Ly / (n * n)
    mean_uy = float(np.mean(uy))
    ux_x, ux_y = spectral_derivatives(ux, KX, KY)
    uy_x, uy_y = spectral_derivatives(uy, KX, KY)
    p_in = float(np.sum(fx * ux + fy * uy) * dA)
    d_drag = float(cfg.zeta * np.sum(ux**2 + uy**2) * dA)
    d_visc = float(cfg.eta * np.sum(ux_x**2 + ux_y**2 + uy_x**2 + uy_y**2) * dA)
    diss = d_drag + d_visc
    budget_rel = abs(p_in - diss) / (abs(p_in) + 1e-300)
    # The transverse average <cos(qy) sin(qy + phi)> contributes the factor 1/2.
    predicted = float(cfg.gamma_T * q * th * eps * math.sin(phase) / (2.0 * cfg.zeta * cfg.Lx))
    return {
        "N": n,
        "phase": phase,
        "eps_h": eps,
        "theta": th,
        "mean_uy": mean_uy,
        "predicted_mean_uy": predicted,
        "relative_prediction_error": abs(mean_uy - predicted) / (abs(predicted) + 1e-300),
        "P_in": p_in,
        "D_drag": d_drag,
        "D_visc": d_visc,
        "D_total": diss,
        "budget_relative_residual": budget_rel,
        "max_abs_uy": float(np.max(np.abs(uy))),
        "max_abs_ux": float(np.max(np.abs(ux))),
    }


def experiment_1_drift_law(cfg: SimConfig, out: Path):
    n = 96 if cfg.mode == "smoke" else 192
    phases = np.linspace(-np.pi, np.pi, 13 if cfg.mode == "smoke" else 25)
    rows = [drift_case(cfg, n, float(ph)) for ph in phases]
    ph = np.array([r["phase"] for r in rows])
    vv = np.array([r["mean_uy"] for r in rows])
    pred_err = np.array([abs(r["mean_uy"] - r["predicted_mean_uy"]) for r in rows])
    A = np.c_[np.sin(ph), np.cos(ph), np.ones_like(ph)]
    coef, *_ = np.linalg.lstsq(A, vv, rcond=None)
    fit = A @ coef
    r2 = 1.0 - float(np.sum((vv - fit) ** 2) / np.sum((vv - vv.mean()) ** 2))
    null_eps = drift_case(cfg, n, math.pi / 2, eps_h=0.0)["mean_uy"]
    null_theta = drift_case(cfg, n, math.pi / 2, theta=0.0)["mean_uy"]
    summary = {
        "fit_sin": float(coef[0]),
        "fit_cos": float(coef[1]),
        "fit_const": float(coef[2]),
        "r2": r2,
        "max_abs_prediction_error": float(np.max(pred_err)),
        "null_eps": float(null_eps),
        "null_theta": float(null_theta),
        "pass": bool(
            r2 > 0.999999
            and abs(coef[1]) < 1e-10
            and abs(coef[2]) < 1e-10
            and np.max(pred_err) < 1e-12
            and abs(null_eps) < 1e-12
            and abs(null_theta) < 1e-12
        ),
    }
    write_csv(out / "experiment_1_drift_law.csv", rows)
    write_json(out / "experiment_1_drift_law_summary.json", summary)
    return summary


def experiment_2_spinodal_peak(cfg: SimConfig, out: Path):
    rng = np.random.default_rng(cfg.seed)
    ny = 128 if cfg.mode == "smoke" else 512
    steps = 1200 if cfg.mode == "smoke" else 4500
    dt = 0.01
    eps = 0.025
    noise = 0.0045
    y = np.arange(ny) * cfg.Ly / ny
    q = 2 * np.pi / cfg.Ly
    pattern = np.sin(q * y + np.pi / 2)
    deltas = np.geomspace(0.008, 1.2, 18 if cfg.mode == "smoke" else 32)
    rows = []
    for Delta in deltas:
        stable = math.sqrt(Delta)
        saddle = -stable
        x = stable + np.zeros(ny)
        alive = np.ones(ny, dtype=bool)
        burn = steps // 2
        samples = []
        for k in range(steps):
            force = Delta - x**2 + eps * pattern
            x = x + dt * force + math.sqrt(2 * noise * dt) * rng.normal(size=ny)
            escaped = x < saddle
            alive &= ~escaped
            x = np.where(escaped, saddle, x)
            x = np.clip(x, saddle - 0.2, 2.5)
            if k >= burn:
                samples.append(x.copy())
        xm = np.mean(samples, axis=0)
        amp = 2.0 * float(np.mean((xm - xm.mean()) * pattern))
        survival = float(np.mean(alive))
        barrier = 4.0 / 3.0 * Delta ** 1.5
        usable = abs(amp) * survival
        rows.append({
            "Delta": float(Delta),
            "barrier": float(barrier),
            "curvature": float(2 * math.sqrt(Delta)),
            "response_amplitude": amp,
            "survival_fraction": survival,
            "usable_gain_proxy": usable,
        })
    gains = np.array([r["usable_gain_proxy"] for r in rows])
    imax = int(np.argmax(gains))
    interior = 0 < imax < len(rows) - 1
    summary = {
        "peak_Delta": rows[imax]["Delta"],
        "peak_gain_proxy": rows[imax]["usable_gain_proxy"],
        "left_gain_proxy": rows[0]["usable_gain_proxy"],
        "right_gain_proxy": rows[-1]["usable_gain_proxy"],
        "interior_peak": interior,
        "pass": bool(interior and gains[imax] > 2 * gains[0] and gains[imax] > 2 * gains[-1]),
    }
    write_csv(out / "experiment_2_spinodal_peak.csv", rows)
    write_json(out / "experiment_2_spinodal_peak_summary.json", summary)
    return summary


def chiral_case(n: int, q1: tuple[int, int], q2: tuple[int, int], p1: float = 0.6, p2: float = 0.9):
    L = 2 * np.pi
    y = np.arange(n) * L / n
    Y, Z = np.meshgrid(y, y, indexing="ij")
    ky = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    KY, KZ = np.meshgrid(ky, ky, indexing="ij")

    def rr(q):
        return q[0] * Y + q[1] * Z

    qT = (q1[0] + q2[0], q1[1] + q2[1])
    X = np.sin(rr(q1) + p1) + np.sin(rr(q2) + p2)
    T = np.sin(rr(qT))

    def dy(f):
        return np.fft.ifft2(1j * KY * np.fft.fft2(f)).real

    def dz(f):
        return np.fft.ifft2(1j * KZ * np.fft.fft2(f)).real

    Xy, Xz = dy(X), dz(X)
    g = Xy * dy(T) + Xz * dz(T)
    fy = -Xy * g
    fz = -Xz * g
    uy = float(np.mean(fy))
    uz = float(np.mean(fz))
    return {"q1": str(q1), "q2": str(q2), "mean_uy": uy, "mean_uz": uz, "tan_theta": uz / uy if abs(uy) > 0 else float("nan")}


def experiment_3_budget(cfg: SimConfig, out: Path):
    n = 128 if cfg.mode == "smoke" else 256
    row = drift_case(cfg, n, math.pi / 2)
    summary = {
        "P_in": row["P_in"],
        "D_total": row["D_total"],
        "budget_relative_residual": row["budget_relative_residual"],
        "pass": bool(row["budget_relative_residual"] < 5e-12),
    }
    write_csv(out / "experiment_3_budget.csv", [row])
    write_json(out / "experiment_3_budget_summary.json", summary)
    return summary


def experiment_4_chiral_3d(cfg: SimConfig, out: Path):
    n = 128 if cfg.mode == "smoke" else 256
    rows = [
        chiral_case(n, (1, 1), (2, -1)),
        chiral_case(n, (1, -1), (2, 1)),
        chiral_case(n, (1, 1), (1, -1)),
        chiral_case(n, (1, 0), (2, 0)),
    ]
    main = rows[0]
    mirror = rows[1]
    balanced = rows[2]
    one_d = rows[3]
    mirror_ok = abs(main["mean_uz"] + mirror["mean_uz"]) < 1e-12 and abs(main["mean_uy"] - mirror["mean_uy"]) < 1e-12
    summary = {
        "main_tan_theta": main["tan_theta"],
        "mirror_sign_reversal": bool(mirror_ok),
        "mirror_z_sum_abs": abs(main["mean_uz"] + mirror["mean_uz"]),
        "mirror_y_difference_abs": abs(main["mean_uy"] - mirror["mean_uy"]),
        "balanced_null_abs_uz": abs(balanced["mean_uz"]),
        "one_d_null_abs_uz": abs(one_d["mean_uz"]),
        "pass": bool(mirror_ok and abs(main["tan_theta"] - 0.25) < 1e-12 and abs(balanced["mean_uz"]) < 1e-12 and abs(one_d["mean_uz"]) < 1e-12),
    }
    write_csv(out / "experiment_4_chiral_3d.csv", rows)
    write_json(out / "experiment_4_chiral_3d_summary.json", summary)
    return summary


def experiment_5_convergence(cfg: SimConfig, out: Path):
    Ns = [48, 64, 96] if cfg.mode == "smoke" else [64, 96, 128, 192, 256]
    rows = [drift_case(cfg, n, math.pi / 2) for n in Ns]
    vals = np.array([r["mean_uy"] for r in rows])
    budgets = np.array([r["budget_relative_residual"] for r in rows])
    ref = vals[-1]
    rel_errors = np.abs(vals - ref) / (abs(ref) + 1e-300)
    for r, err in zip(rows, rel_errors):
        r["relative_error_to_finest"] = float(err)
    summary = {
        "finest_N": Ns[-1],
        "finest_mean_uy": float(ref),
        "coarsest_relative_error_to_finest": float(rel_errors[0]),
        "coarsest_budget_residual": float(budgets[0]),
        "finest_budget_residual": float(budgets[-1]),
        "budget_residual_decay_factor": float(budgets[0] / max(budgets[-1], 1e-300)),
        "max_budget_residual": float(np.max(budgets)),
        "pass": bool(rel_errors[0] < 0.08 and rel_errors[-2] < 0.02 and budgets[-1] < 1e-10 and budgets[0] > 1e3 * budgets[-1]),
    }
    write_csv(out / "experiment_5_convergence.csv", rows)
    write_json(out / "experiment_5_convergence_summary.json", summary)
    return summary


def try_make_plots(out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    def read_csv(path: Path):
        with path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    rows = read_csv(out / "experiment_1_drift_law.csv")
    ph = np.array([float(r["phase"]) for r in rows])
    v = np.array([float(r["mean_uy"]) for r in rows])
    plt.figure(figsize=(5, 3.2))
    plt.plot(ph, v, "o-")
    plt.xlabel("phase phi")
    plt.ylabel("mean uy")
    plt.tight_layout()
    plt.savefig(out / "fig_experiment_1_drift_law.png", dpi=180)
    plt.close()

    rows = read_csv(out / "experiment_2_spinodal_peak.csv")
    Delta = np.array([float(r["Delta"]) for r in rows])
    gain = np.array([float(r["usable_gain_proxy"]) for r in rows])
    surv = np.array([float(r["survival_fraction"]) for r in rows])
    fig, ax1 = plt.subplots(figsize=(5, 3.2))
    ax1.loglog(Delta, gain, "o-", label="usable gain proxy")
    ax1.set_xlabel("spinodal distance Delta")
    ax1.set_ylabel("gain proxy")
    ax2 = ax1.twinx()
    ax2.semilogx(Delta, surv, "s--", color="tab:orange", label="survival")
    ax2.set_ylabel("survival")
    fig.tight_layout()
    fig.savefig(out / "fig_experiment_2_spinodal_peak.png", dpi=180)
    plt.close(fig)

    rows = read_csv(out / "experiment_5_convergence.csv")
    Ns = np.array([int(r["N"]) for r in rows])
    err = np.array([float(r["relative_error_to_finest"]) for r in rows])
    plt.figure(figsize=(5, 3.2))
    plt.loglog(Ns, err + 1e-16, "o-")
    plt.xlabel("N")
    plt.ylabel("relative error to finest")
    plt.tight_layout()
    plt.savefig(out / "fig_experiment_5_convergence.png", dpi=180)
    plt.close()


def collect_environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--out", default="results/latest")
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = SimConfig(mode=args.mode, seed=args.seed)
    out = ensure_dir(Path(args.out).resolve())
    t0 = time.time()
    print(f"[start] mode={cfg.mode} out={out}", flush=True)
    write_json(out / "environment.json", {"config": asdict(cfg), "environment": collect_environment()})

    summaries: dict[str, Any] = {}
    for name, fn in [
        ("experiment_1_drift_law", experiment_1_drift_law),
        ("experiment_2_spinodal_peak", experiment_2_spinodal_peak),
        ("experiment_3_budget", experiment_3_budget),
        ("experiment_4_chiral_3d", experiment_4_chiral_3d),
        ("experiment_5_convergence", experiment_5_convergence),
    ]:
        print(f"[run] {name}", flush=True)
        summaries[name] = fn(cfg, out)
        print(f"[done] {name}: pass={summaries[name].get('pass')}", flush=True)

    if not args.no_plots:
        try_make_plots(out)
    summaries["all_pass"] = all(bool(v.get("pass")) for v in summaries.values() if isinstance(v, dict))
    summaries["elapsed_seconds"] = time.time() - t0
    write_json(out / "summary.json", summaries)
    print(json.dumps(summaries, indent=2, sort_keys=True), flush=True)
    return 0 if summaries["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
