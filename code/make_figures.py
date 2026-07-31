"""Regenerate the four numerical figures included in the manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="figures", help="Output directory")
args = parser.parse_args()
output_dir = Path(args.out)
output_dir.mkdir(parents=True, exist_ok=True)
# Match the manuscript's Computer Modern style without requiring LaTeX.
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 1.6, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 4.0,
    "savefig.bbox": "tight", "savefig.dpi": 300,
    # Embed TrueType rather than Type 3 fonts.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]

def save_figure(figure: plt.Figure, filename: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / filename)
    plt.close(figure)

# ===================== FIG 2: gain ranking =====================
fig, axs = plt.subplots(2, 2, figsize=(6.8, 5.0))

# (a) First-order spinodal: chi(h0) from implicit 1D continuation.
A = kappa = 1.0; xi = 1.0; cw = 0.5; M = 1.0; S = 2.0
Lx = 24.0; Nx = 481
xg = np.linspace(0, Lx, Nx); dx = xg[1] - xg[0]
def relax1d(h0, phi, dt=0.5, nsteps=2500):
    al = 1 + dt * M * S
    ab = np.zeros((3, Nx))
    ab[0, 1:] = -dt * M * kappa / dx**2
    ab[2, :-1] = -dt * M * kappa / dx**2
    ab[1, :] = al + 2 * dt * M * kappa / dx**2
    ab[1, 0] = al + 2 * dt * M * kappa / dx**2 + 2 * dt * M * cw / dx
    ab[0, 1] = -2 * dt * M * kappa / dx**2
    ab[1, -1] = 1.0; ab[2, -2] = 0.0
    for _ in range(nsteps):
        rhs = al * phi - dt * M * A * phi * (phi**2 - 1)
        rhs[0] += dt * M * (2.0 / dx) * h0
        rhs[-1] = 1.0
        phi = solve_banded((1, 1), ab, rhs)
    return phi
def Xeq(phi):
    return np.interp(0, phi, xg) if (phi[0] < 0 < phi[-1]) else (0.0 if phi[0] >= 0 else Lx)
hs = np.arange(-0.70, -0.801, -0.005)
phi = np.tanh((xg - 0.2) / (np.sqrt(2) * xi))
Xs = []
for h0 in hs:
    phi = relax1d(h0, phi)
    Xs.append(Xeq(phi))
Xs = np.array(Xs)
chi = np.abs(np.gradient(Xs, hs))
ax = axs[0, 0]
ax.semilogy(-hs, chi, "o-", color=C[0], ms=3.5)
ax.set_xlabel(r"$-h_0$ (distance to spinodal $\to$)")
ax.set_ylabel(r"$\chi=|dX_{\rm eq}/dh_0|$")
ax.set_title("(a) 1st-order spinodal: amplification", loc="left")

# (b) Critical wetting: saturation.
av = np.logspace(-2.3, -0.3, 60)
b_ = 1.0; gamma = 2 * np.sqrt(2) / 3; qf = 2 * np.pi / 64
chi_cw = av * xi / (av**2 + 2 * b_ * gamma * qf**2 * xi**2)
G_fixed = qf * chi_cw
G_opt = np.full_like(av, np.sqrt(2) / (4 * np.sqrt(b_ * gamma)))
ax = axs[0, 1]
ax.loglog(av, G_opt, "-", color=C[2], label=r"$G_{\rm opt}$ (at $q_{\rm opt}$)")
ax.loglog(av, G_fixed, "--", color=C[1], label=r"$G$ (fixed $q$)")
ax.set_xlabel(r"$a$ (distance to critical wetting $\to 0$)")
ax.set_ylabel("gain")
ax.legend(frameon=False)
ax.set_title("(b) critical wetting: saturation", loc="left")

# (c) Bulk criticality: K ~ t^{3nu-1}.
from critical_scaling import gain_k
ts = np.logspace(np.log10(0.005), np.log10(0.1), 12)
Ks = np.array([abs(gain_k(t)[0]) for t in ts])
ax = axs[1, 0]
ax.loglog(ts, Ks, "o", color=C[0], ms=4, label="numerics (exact Jost)")
sl = np.polyfit(np.log(ts), np.log(Ks), 1)
ax.loglog(ts, np.exp(sl[1]) * ts**0.89, "-", color=C[3],
          label=r"$t^{\,3\nu-1}=t^{0.89}$")
ax.set_xlabel(r"$t=1-T/T_c$"); ax.set_ylabel(r"$|K|$")
ax.legend(frameon=False)
ax.set_title("(c) bulk criticality: suppression", loc="left")

# (d) van der Waals range extension.
gv = 2 * np.sqrt(2) / 3; qv = 2 * np.pi / 64; gT = 0.1
def gain_SR(L):
    d = np.exp(-L); k = np.exp(-L)
    return gT * qv * d / (gv * qv**2 + k)
def gain_LR(L):
    d = 2 / L**3; k = 6 / L**4
    return gT * qv * d / (gv * qv**2 + k)
Ls = np.linspace(2, 14, 60)
ax = axs[1, 1]
ax.semilogy(Ls, [gain_LR(L) / gain_SR(L) for L in Ls], color=C[1])
ax.axhline(1, color="0.6", lw=0.8, ls=":")
ax.set_xlabel(r"film thickness $\ell/\xi$")
ax.set_ylabel(r"gain$_{\rm vdW}$ / gain$_{\rm SR}$")
ax.set_title("(d) van der Waals: range extension", loc="left")

save_figure(fig, "fig2_ranking.pdf")
print("fig2_ranking.pdf written")

# ===================== FIG 3: drift law =====================
from phase_field import drift_velocity
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.3))
phs = np.linspace(-np.pi, np.pi, 13)
Vs = np.array([drift_velocity(0.02, 0.05, p)[0] for p in phs])
amp = Vs[np.argmin(np.abs(phs - np.pi / 2))]
ax = axs[0]
ax.plot(phs, 1e6 * Vs, "o", color=C[0], ms=4)
ax.plot(phs, 1e6 * amp * np.sin(phs), "-", color=C[3], lw=1.2,
        label=r"$\propto\sin\varphi$")
ax.set_xlabel(r"$\varphi$"); ax.set_ylabel(r"$V_{\rm drift}\times10^{6}$")
ax.legend(frameon=False); ax.set_title("(a) phase law", loc="left")
Ths = np.array([0.01, 0.025, 0.05, 0.1, 0.2])
VT = np.array([drift_velocity(0.02, t, np.pi / 2)[0] for t in Ths])
ax = axs[1]
ax.plot(Ths, 1e6 * VT, "o", color=C[0], ms=4)
ax.plot(Ths, 1e6 * (VT[0] / Ths[0]) * Ths, "-", color=C[3], lw=1.2)
ax.set_xlabel(r"$\Theta$"); ax.set_ylabel(r"$V_{\rm drift}\times10^{6}$")
ax.set_title("(b) exact linearity in $\\Theta$", loc="left")
ehs = np.array([0.001, 0.002, 0.004, 0.01, 0.02, 0.05])
Ve = np.array([drift_velocity(e, 0.05, np.pi / 2)[0] / e for e in ehs])
ax = axs[2]
ax.semilogx(ehs, 1e6 * Ve, "o-", color=C[0], ms=4)
ax.axhline(1e6 * Ve[0], color=C[3], lw=1.0, ls="--", label="linear limit")
ax.set_xlabel(r"$\varepsilon_h$"); ax.set_ylabel(r"$V/\varepsilon_h\times10^{6}$")
ax.legend(frameon=False)
ax.set_title(r"(c) $\mathcal{O}(\varepsilon_h^2)$ correction", loc="left")
save_figure(fig, "fig3_driftlaw.pdf")
print("fig3_driftlaw.pdf written")

# ===================== FIG 4: noise =====================
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.3))
# (a) Kramers MFPT
Dlt = 1.0
Vp = lambda x: -x**3 / 3 + Dlt * x
z = np.linspace(-4, 3.0, 12000); dz = z[1] - z[0]
def mfpt(Dn):
    inner = np.cumsum(np.exp(-Vp(z) / Dn)) * dz
    m = (z >= -1.0) & (z <= 2.5)
    return np.sum(np.exp(Vp(z[m]) / Dn) * inner[m]) * dz / Dn
Ds = np.linspace(0.03, 0.08, 9)
taus = [mfpt(d) for d in Ds]
ax = axs[0]
ax.plot(1 / Ds, np.log(taus), "o", color=C[0], ms=4)
sl = np.polyfit(1 / Ds, np.log(taus), 1)
ax.plot(1 / Ds, np.polyval(sl, 1 / Ds), "-", color=C[3], lw=1.2,
        label=rf"slope ${sl[0]:.3f}\simeq4/3$")
ax.set_xlabel(r"$1/D$"); ax.set_ylabel(r"$\ln\tau$")
ax.legend(frameon=False); ax.set_title("(a) Kramers exponent", loc="left")
# (b) Sub-threshold v_net(D).
L = 2 * np.pi; N = 400
xs = np.linspace(0, L, N, endpoint=False); dxs = L / N
XX, YY = np.meshgrid(xs, xs, indexing="ij")
Vsh = lambda xx: np.sin(xx) + 0.2 * np.sin(2 * xx)
def vmean(F, Dn):
    J = np.sum(np.exp((Vsh(XX) - Vsh(XX - YY) - F * YY) / Dn)) * dxs * dxs
    return L * Dn * (1 - np.exp(-L * F / Dn)) / J
Dg = np.logspace(np.log10(0.05), np.log10(2.0), 12)
vn = [abs(0.5 * (vmean(0.4, d) + vmean(-0.4, d))) for d in Dg]
ax = axs[1]
ax.semilogx(Dg, 1e3 * np.array(vn), "o-", color=C[0], ms=4)
ax.set_xlabel(r"noise $D$"); ax.set_ylabel(r"$|v_{\rm net}|\times10^{3}$")
ax.set_title("(b) noise-enabled drift", loc="left")
# (c) thermal cap from k_B T_abs
Dl = np.logspace(-3, 0, 200)
chi_mf = 1 / (2 * np.sqrt(Dl))
ax = axs[2]
ax.loglog(Dl, chi_mf, "-", color=C[0], label=r"mean field $\chi=\frac{1}{2\sqrt{\Delta}}$")
for nT, Tv, col in [(8, 0.02, C[1]), (8, 0.002, C[2])]:
    Dmin = (3 * nT * Tv / 4)**(2 / 3)
    ax.axvline(Dmin, color=col, ls="--", lw=1.0)
    ax.plot([Dmin], [1 / (2 * np.sqrt(Dmin))], "s", color=col, ms=5,
            label=rf"$\chi_{{\max}}(k_BT={Tv})$")
ax.set_xlabel(r"$\Delta$ (distance to spinodal)")
ax.set_ylabel(r"$\chi$")
ax.legend(frameon=False, fontsize=6.5)
ax.set_title(r"(c) thermal cap", loc="left")
save_figure(fig, "fig4_noise.pdf")
print("fig4_noise.pdf written")

# ===================== FIG 5: transverse chirality =====================
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5))
def hall_numeric(q1, q2, p1, p2, N=128, Lh=2 * np.pi, zeta=1.0):
    yv = np.arange(N) * Lh / N
    Y, Z = np.meshgrid(yv, yv, indexing="ij")
    rr = lambda qq: qq[0] * Y + qq[1] * Z
    qT = (q1[0] + q2[0], q1[1] + q2[1])
    dXf = np.sin(rr(q1) + p1) + np.sin(rr(q2) + p2)
    Tf = np.sin(rr(qT))
    ky = 2 * np.pi * np.fft.fftfreq(N, d=Lh / N)
    KY, KZ = np.meshgrid(ky, ky, indexing="ij")
    dY = lambda f: np.fft.ifft2(1j * KY * np.fft.fft2(f)).real
    dZ = lambda f: np.fft.ifft2(1j * KZ * np.fft.fft2(f)).real
    g = dY(dXf) * dY(Tf) + dZ(dXf) * dZ(Tf)
    return (-dY(dXf) * g).mean() / zeta, (-dZ(dXf) * g).mean() / zeta
# (a) Balanced and chiral selection rules.
cases = {"balanced\n$(1,1),(1,-1)$": ((1, 1), (1, -1)),
         "chiral\n$(1,1),(2,-1)$": ((1, 1), (2, -1)),
         "chiral\n$(1,2),(3,-2)$": ((1, 2), (3, -2))}
uy_list, uz_list = [], []
for k, (q1, q2) in cases.items():
    uy, uz = hall_numeric(q1, q2, 0.6, 0.9)
    uy_list.append(uy); uz_list.append(uz)
ax = axs[0]
xpos = np.arange(len(cases))
ax.bar(xpos - 0.18, uy_list, 0.36, color=C[0], label=r"$\langle u_y\rangle$ (long.)")
ax.bar(xpos + 0.18, uz_list, 0.36, color=C[1], label=r"$\langle u_z\rangle$ (transv.)")
ax.set_xticks(xpos); ax.set_xticklabels(cases.keys(), fontsize=7)
ax.axhline(0, color="0.4", lw=0.8)
ax.legend(frameon=False); ax.set_ylabel("mean drift")
ax.set_title("(a) chirality selection rule", loc="left")
# (b) Even phase law cos(phi1+phi2).
phis = np.linspace(-np.pi, np.pi, 17)
uzp = [hall_numeric((1, 1), (2, -1), p / 2, p / 2)[1] for p in phis]
ax = axs[1]
ax.plot(phis, uzp, "o", color=C[1], ms=4)
a0 = uzp[np.argmin(np.abs(phis))]
ax.plot(phis, a0 * np.cos(phis), "-", color=C[3], lw=1.2,
        label=r"$\propto\cos(\varphi_1+\varphi_2)$")
ax.set_xlabel(r"$\varphi_1+\varphi_2$"); ax.set_ylabel(r"$\langle u_z\rangle$")
ax.legend(frameon=False)
ax.set_title("(b) even phase law (2nd order)", loc="left")
save_figure(fig, "fig5_transverse.pdf")
print("fig5_transverse.pdf written")
print(f"All manuscript figures written to {output_dir.resolve()}")
