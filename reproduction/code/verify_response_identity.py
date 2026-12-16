"""Standalone first-variation verification; NumPy, SciPy and SymPy only."""
_CHECKS = []
def leg(name, result, detail, role="decisive"):
    if result is not True and result is not False and result is not None:
        raise TypeError("Non-native proof value in "+name)
    _CHECKS.append((name,result,role))
    print(name, result, role, detail)
def decide():
    if not _CHECKS or any(value is not True for _,value,_ in _CHECKS):
        raise AssertionError("At least one verification obligation is false or unresolved")
    print("All exact and numerical obligations hold")
import sys
import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef

def prog(s): print("PROGRESS:", s, flush=True)

x, t = sp.symbols('x t', real=True)          # t = q*y
q, L, zeta = sp.symbols('q L zeta', positive=True)
Th, gT, v, C, c, eps, h0 = sp.symbols('Theta gamma_T varphi C c epsilon h0', real=True)
j = sp.Symbol('j', integer=True, nonnegative=True)   # generic mode k=j+2 (k>=2)
Fn = lambda n: sp.Function(n, real=True)(x)
F2 = lambda n: sp.Function(n, real=True)(x, t)
P, E, a = Fn('P'), Fn('E'), Fn('a')
rho0 = (1 + P) / 2
Px, Ex = P.diff(x), E.diff(x)
Lap = lambda f: sp.diff(f, x, 2) + q**2 * sp.diff(f, t, 2)       # d_y = q d_t
Lq = lambda f: -f.diff(x, 2) + (q**2 + 3 * P**2 - 1) * f
Ty = Th * q * sp.cos(t)                                           # T_y

def force(phi):
    px, py = sp.diff(phi, x), q * sp.diff(phi, t)
    return -gT * C * Ty * px * py, gT * C * Ty * px**2            # full projected force

def modes(tag, ks):
    return sum(Fn(f'{tag}c{i}') * sp.cos(k * t) + Fn(f'{tag}s{i}') * sp.sin(k * t)
               for i, k in enumerate(ks))

def yavg(expr):
    """Exact average over t in [0,2pi] via exponential orthogonality (integer modes)."""
    e = sp.expand(sp.expand(expr).rewrite(sp.exp), power_exp=True)
    tot = 0
    for term in sp.Add.make_args(e):
        coef, ex = term.as_independent(t)
        ex = sp.powsimp(ex)
        if ex == 1:
            m = sp.Integer(0)
        else:
            if ex.func != sp.exp:
                raise RuntimeError("unexpected t-dependence: %s" % ex)
            m = sp.simplify(ex.args[0] / (sp.I * t))
            if m.has(t):
                raise RuntimeError("non-pure mode")
        if m == 0:
            tot += coef
        elif m.is_zero is False:     # integer m != 0 -> integral vanishes
            pass
        else:
            raise RuntimeError("undecided mode number %s" % m)
    tot = sp.expand(tot).replace(lambda e_: isinstance(e_, sp.exp), sp.expand_complex)
    return sp.expand(tot)

def zs(expr):
    e = sp.simplify(sp.expand(expr))
    if e == 0: return True
    r = e.equals(0)
    return True if r is True else (False if r is False else None)

def comb(lst):
    if any(s is False for s in lst): return False
    if any(s is None for s in lst): return None
    return True

# ---------------- Leg A: linearization ----------------
al, be = Fn('alpha'), Fn('beta')
chi = modes('chi', [0, 2, 3, j + 2])
phi1 = al * sp.sin(t + v) + be * sp.cos(t + v) + chi
phi = P + eps * phi1
dF = sp.diff(-Lap(phi) + phi**3 - phi, eps).subs(eps, 0)
lin = -Lap(phi1) + (3 * P**2 - 1) * phi1
sA = [zs(dF - lin)]
sA.append(zs(2 * yavg(dF * sp.sin(t + v)) - Lq(al)))
sA.append(zs(2 * yavg(dF * sp.cos(t + v)) - Lq(be)))
dbc = sp.diff(sp.diff(phi, x) - c * phi + (h0 + eps * sp.sin(t + v)), eps).subs(eps, 0)
sA.append(zs(2 * yavg(dbc * sp.sin(t + v)) - (al.diff(x) - c * al + 1)))
sA.append(zs(2 * yavg(dbc * sp.cos(t + v)) - (be.diff(x) - c * be)))
# alpha=E solves the projected ODE and BC; delta=alpha-E (and beta) solve the homogeneous problem -> 0 by invertibility
sA.append(zs(Lq(E).subs(E.diff(x, 2), (q**2 + 3 * P**2 - 1) * E)))
E0, Ep0 = sp.symbols('E0 Ep0')
sA.append(zs((Ep0 - c * E0 + 1).subs(Ep0, c * E0 - 1)))
prog("leg A done %s" % sA)

# ---------------- Leg B: zeroth-order pressure ----------------
p0 = gT * q * Th * a * sp.sin(t)
fx0, fy0 = force(P)
rule = {a.diff(x, 2): q**2 * a - q * C * Px**2}
resB1 = (Lap(p0) - (sp.diff(fx0, x) + q * sp.diff(fy0, t))).subs(rule)
ap = sp.Symbol('ap')
neu = (sp.diff(p0, x) - fx0).subs(a.diff(x), ap)      # d_x p0 - f0x
resB2 = neu.subs(ap, 0)                               # a'(0)=a'(L)=0
u0y = (fy0 - q * sp.diff(p0, t)) / zeta
resB3 = u0y - gT * q * Th / zeta * (C * Px**2 - q * a) * sp.cos(t)
sB = [zs(resB1), zs(resB2), zs(resB3)]
prog("leg B done %s" % sB)

# ---------------- Leg C: first-order observable ----------------
phi2 = F2('phi2'); u2 = F2('u2')
phi1C = E * sp.sin(t + v) + chi
phiC = P + eps * phi1C + eps**2 * phi2
fx, fy = force(phiC)
f1x = sp.diff(fx, eps).subs(eps, 0)      # enters only the p1 Poisson/Neumann problem
f1y = sp.diff(fy, eps).subs(eps, 0)
p1 = modes('p', [0, 1, 2, j + 2])
u1y = (f1y - q * sp.diff(p1, t)) / zeta
uy = u0y + eps * u1y + eps**2 * u2
num = (1 + phiC) / 2 * uy
den = (1 + phiC) / 2
dnum = yavg(sp.diff(num, eps).subs(eps, 0))
num0 = yavg(num.subs(eps, 0))
den0 = yavg(den.subs(eps, 0))
dden = yavg(sp.diff(den, eps).subs(eps, 0))
sC = []
sC.append(zs(yavg(q * sp.diff(p1, t))))                       # <d_y p1> = 0
sC.append(zs(yavg(rho0 * q * sp.diff(p1, t))))                # <rho0 d_y p1> = 0
sC.append(zs(num0))                                           # U(0)=0
sC.append(zs(den0 - rho0))
sC.append(zs(yavg(u1y) - gT * C * q * Th / zeta * Px * Ex * sp.sin(v)))
sC.append(zs(yavg(phi1C * u0y) / 2 - gT * q * Th * sp.sin(v) / (4 * zeta) * E * (C * Px**2 - q * a)))
names = {f.func.__name__ for f in dnum.atoms(AppliedUndef)}
sC.append(names <= {'P', 'E', 'a'})                           # no chi / p1 / phi2 / u2 survive
print("denominator derivative (chi k=0 only, killed by U(0)=0):", sp.simplify(dden))
prog("leg C done %s" % sC)

# ---------------- Leg D: final residual ----------------
N = sp.Integral(rho0, (x, 0, L))
Mh_int = 2 * C * rho0 * Px * Ex + E / 2 * (C * Px**2 - q * a)
resid_int = sp.simplify(sp.expand(dnum - gT * q * Th * sp.sin(v) / (2 * zeta) * Mh_int))
Uprime = sp.Integral(dnum, (x, 0, L)) / N - sp.Integral(num0, (x, 0, L)) / N**2 * sp.Integral(dden, (x, 0, L))
target = gT * q * Th * sp.sin(v) * sp.Integral(Mh_int, (x, 0, L)) / (2 * zeta * N)
sD = [zs(resid_int), zs(sp.Integral(resid_int, (x, 0, L)).doit())]
print("integrand residual:", resid_int)
prog("leg D done %s" % sD)

# ---------------- Numerical corroboration ----------------
def numerics(h0v, Lv, qv, trivial=False):
    from scipy.integrate import solve_bvp, simpson
    cv, Cv = 0.5, 3 / (2 * np.sqrt(2)); zv, gv, Tv, vv = 1.7, 0.9, 0.6, 0.7
    xs = np.linspace(0, Lv, 2001); mesh = xs[::50]
    def bvp(fun, bc, guess):
        s = solve_bvp(fun, bc, mesh, guess, tol=1e-10, max_nodes=300000)
        if s.status != 0: raise RuntimeError("solve_bvp failed")
        return s
    s0 = 0.0 if trivial else 0.3
    gP = np.vstack([1 - s0 * np.exp(-(Lv - mesh)), s0 * np.exp(-(Lv - mesh))])
    sP = bvp(lambda X, Y: np.vstack([Y[1], Y[0]**3 - Y[0]]),
             lambda A, B: np.array([A[1] - cv * A[0] + h0v, B[0] - 1]), gP)
    sE = bvp(lambda X, Y: np.vstack([Y[1], (qv**2 + 3 * sP.sol(X)[0]**2 - 1) * Y[0]]),
             lambda A, B: np.array([A[1] - cv * A[0] + 1, B[0]]), np.zeros((2, mesh.size)))
    sa = bvp(lambda X, Y: np.vstack([Y[1], qv**2 * Y[0] - qv * Cv * sP.sol(X)[1]**2]),
             lambda A, B: np.array([A[1], B[1]]), np.zeros((2, mesh.size)))
    def Bf(X): return gv * Cv * Tv * qv**2 * sP.sol(X)[1] * sE.sol(X)[0]
    def Bp(X):
        Pn, Pp, En, Ep = sP.sol(X)[0], sP.sol(X)[1], sE.sol(X)[0], sE.sol(X)[1]
        return gv * Cv * Tv * qv**2 * ((Pn**3 - Pn) * En + Pp * Ep)
    def Af(X): return 2 * gv * Cv * Tv * qv * sP.sol(X)[1] * sE.sol(X)[1]
    spi = bvp(lambda X, Y: np.vstack([Y[1], 4 * qv**2 * Y[0] - Bp(X) / 2 + qv * Af(X)]),
              lambda A, B: np.array([A[1] + Bf(np.array([0.0]))[0] / 2, B[1] + Bf(np.array([Lv]))[0] / 2]),
              np.zeros((2, mesh.size)))
    Pn, Pp = sP.sol(xs); En, Ep = sE.sol(xs); an = sa.sol(xs)[0]; pi_ = spi.sol(xs)[0]
    rho = (1 + Pn) / 2
    tt = 2 * np.pi * (np.arange(64) + 0.5) / 64
    T_ = tt[None, :]
    u0 = gv * qv * Tv / zv * (Cv * Pp**2 - qv * an)[:, None] * np.cos(T_)
    ph1 = En[:, None] * np.sin(T_ + vv)
    f1y = 2 * gv * Cv * Tv * qv * (Pp * Ep)[:, None] * np.cos(T_) * np.sin(T_ + vv)
    u1 = (f1y + 2 * qv * pi_[:, None] * np.sin(2 * T_ + vv)) / zv
    dn = simpson((rho[:, None] * u1 + 0.5 * ph1 * u0).mean(1), x=xs)
    n0 = simpson((rho[:, None] * u0).mean(1), x=xs)
    d0 = simpson(rho, x=xs); dd = simpson(ph1.mean(1) / 2, x=xs)
    Up = (dn * d0 - n0 * dd) / d0**2
    Mh = simpson(2 * Cv * rho * Pp * Ep + En / 2 * (Cv * Pp**2 - qv * an), x=xs) / (zv * d0)
    return Up, gv * qv * Tv * np.sin(vv) * Mh / 2

def num_leg():
    try:
        r = []
        for args in [(0.8, 3.0, 1.3), (-0.4, 2.0, 0.7)]:
            Up, tg = numerics(*args)
            print("numeric U'(0), target:", Up, tg)
            r.append(abs(Up - tg) <= 1e-6 * (abs(tg) + 1e-12))
        Up, tg = numerics(0.5, 3.0, 1.3, trivial=True)
        print("trivial P=1:", Up, tg)
        r.append(abs(Up) < 1e-9 and abs(tg) < 1e-9)
        return all(r)
    except Exception as ex:
        print("numerics operational issue:", ex)
        return None

numval = num_leg()
prog("numerics done %s" % numval)

leg("A_linearization", comb(sA), "dF projected on sin/cos(t+v), BCs, E eq", role="decisive")
leg("B_zeroth_pressure", comb(sB), "Poisson, Neumann, u0y", role="decisive")
leg("C_first_order_observable", comb(sC), "chi, p1, denominator, U(0)=0", role="decisive")
leg("D_final_residual", comb(sD), "integrand difference simplifies to 0", role="decisive")
leg("numeric_bvp_fourier", numval, "solve_bvp + Fourier p1 + quadrature", role="corroborative")
decide()
