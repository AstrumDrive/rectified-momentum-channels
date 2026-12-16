"""Standalone half-line fold verification with exact domain restrictions."""
_CHECKS=[]
def leg(name,result,detail,role="decisive"):
    if result is not True and result is not False and result is not None:
        raise TypeError(name)
    _CHECKS.append((name,result,role))
    print(name,result,role,detail)
def decide():
    if not _CHECKS or any(v is not True for _,v,_ in _CHECKS):
        raise AssertionError("False or unresolved verification obligation")
    print("All exact and numerical obligations hold")
import sympy as sp
import numpy as np

def P(msg):
    print("PROGRESS", msg, flush=True)

r2 = sp.sqrt(2)
x = sp.symbols('x', real=True)
X = sp.symbols('X', positive=True)
s = sp.symbols('s', real=True)
t = sp.symbols('t', positive=True)
p = sp.symbols('p', real=True)

def H(z):
    return z**2/r2 + z/2 - 1/r2

def safe(fn):
    try:
        return fn()
    except Exception as e:
        print("  (unresolved: %s)" % type(e).__name__, flush=True)
        return None

def exact_zero(e):
    """True: simplifies to 0. False: certified nonzero at a domain point. None: unresolved."""
    def run():
        e2 = sp.simplify(e)
        if e2 == 0:
            return True
        fs = list(e2.free_symbols)
        # domain-valid exact rational point: positive symbols and x>=0 get 3/7; s in (-1,0) gets -1/3
        sub = {f: (sp.Rational(3, 7) if (f.is_positive or f.name == 'x') else sp.Rational(-1, 3)) for f in fs}
        val = sp.simplify(e2.subs(sub))
        if val.is_zero is False:
            return False
        return None
    return safe(run)

def as_bool(v):
    if v is None:
        return None
    return bool(v)

def combine(vals):
    if any(v is False for v in vals):
        return False
    if any(v is None for v in vals):
        return None
    return True

def record(name, vals, role="decisive"):
    v = combine(vals)
    tag = {True: "OK", False: "FAIL", None: "INCONCLUSIVE"}[v]
    print("CHECK %s: %s  sub=%s" % (name, tag, vals), flush=True)
    leg(name, v, str(vals), role=role)

sstar = -1/(2*r2)
hstar = -9*r2/16

# ---------------- Leg A: direct profile ----------------
P("A direct profile")
phi = sp.tanh((x - X)/r2)
d1 = sp.diff(phi, x)
d2 = sp.diff(phi, x, 2)
phi0 = phi.subs(x, 0)
dphi0 = d1.subs(x, 0)
A = [
    exact_zero(d2 - phi*(phi**2 - 1)),
    as_bool(safe(lambda: sp.limit(phi, x, sp.oo) == 1)),
    as_bool(safe(lambda: sp.limit(d1, x, sp.oo) == 0)),
    exact_zero(d1**2/2 - (phi**2 - 1)**2/4),
    exact_zero(dphi0 - (1 - phi0**2)/r2),
    exact_zero(sp.Rational(1, 2)*phi0 - dphi0 - H(phi0)),
]
record("A_direct_profile", A)

# ---------------- Leg B: first integral with domain ----------------
P("B first integral with domain")
sval = -t/(1 + t)                       # s in (-1,0) <-> t>0
w_expected = (1 + 2*t)/(1 + t)**2
B = [exact_zero((1 - sval**2) - w_expected),
     as_bool(safe(lambda: sp.simplify(w_expected).is_positive is True))]

def root_step():
    roots = sp.solve(sp.Eq(p**2/2 - (sval**2 - 1)**2/4, 0), p)
    roots = [sp.simplify(r) for r in roots]
    pos = [r for r in roots if r.is_positive is True]
    if len(roots) != 2 or len(pos) != 1:
        return None
    return pos[0]
root = safe(root_step)
if root is None:
    B.append(None)
else:
    sech2_pos = safe(lambda: (1/sp.cosh(X/r2)**2).is_positive is True)
    B.append(sech2_pos)
    B.append(exact_zero(dphi0 - 1/(r2*sp.cosh(X/r2)**2)))
    B.append(exact_zero(root.subs(t, -phi0/(1 + phi0)) - dphi0))
    B.append(exact_zero((sval/2 - root) - H(sval)))
record("B_first_integral_domain", B)

# ---------------- Leg C: fold in s ----------------
P("C fold")
Hp = sp.diff(H(s), s)
Hpp = sp.diff(H(s), s, 2)
C = [
    exact_zero(Hp - (r2*s + sp.Rational(1, 2))),
    as_bool(safe(lambda: sp.solveset(Hp, s, sp.S.Reals) == sp.FiniteSet(sstar))),
    as_bool(safe(lambda: sp.solveset(Hp, s, sp.Interval.open(-1, 0)) == sp.FiniteSet(sstar))),
    as_bool(safe(lambda: bool(sstar > -1) and bool(sstar < 0))),
    exact_zero(H(sstar) - hstar),
    exact_zero(Hpp - r2),
    exact_zero(sp.expand(H(s) - hstar - (s - sstar)**2/r2)),
]
def t_route():
    num = sp.numer(sp.together(sp.diff(H(sval), t)))
    sols = sp.solveset(sp.expand(num), t, sp.Interval.open(0, sp.oo))
    if not isinstance(sols, sp.FiniteSet) or len(sols) != 1:
        return None
    return exact_zero(list(sols)[0] - 1/(2*r2 - 1))
C.append(safe(t_route))
record("C_fold_exact", C)

# ---------------- Leg D: X-parametrization ----------------
P("D parametrization regularity")
spr = lambda z: -(1 - z**2)/r2
sX = -sp.tanh(X/r2)
Xs = r2*sp.atanh(1/(2*r2))
dh = Hp*spr(s)
d2h = sp.diff(dh, s)*spr(s)
hX = H(sX)
h_sym = sp.symbols('h', real=True)
F_sh = H(s) - h_sym
D = [
    exact_zero(sp.diff(F_sh, h_sym) + 1),
    exact_zero(sp.diff(sX, X) - spr(sX)),
    combine([exact_zero(spr(sval) + (1 + 2*t)/(r2*(1 + t)**2)), safe(lambda: (-(1 + 2*t)/(r2*(1 + t)**2)).is_negative)]),
    as_bool(safe(lambda: sp.limit(sX, X, 0, '+') == 0)),
    as_bool(safe(lambda: sp.limit(sX, X, sp.oo) == -1)),
    as_bool(safe(lambda: bool(sp.Rational(1, 1)/(2*r2) > 0) and bool(sp.Rational(1, 1)/(2*r2) < 1) and bool((1 + 1/(2*r2))/(1 - 1/(2*r2)) > 1))),  # exact: a=1/(2*sqrt2) in (0,1) => atanh(a)=log((1+a)/(1-a))/2>0, sqrt2>0 => X*>0
    exact_zero(sX.subs(X, Xs) - sstar),
    exact_zero(dh.subs(s, sstar)),
    exact_zero(d2h.subs(s, sstar) - 49*r2/128),
    exact_zero(sp.diff(hX, X).subs(X, Xs)),
    exact_zero(sp.diff(hX, X, 2).subs(X, Xs) - 49*r2/128),
]
record("D_X_regularity", D)

# ---------------- Corroborative float legs ----------------
P("corroborative numerics")
def grid_leg():
    g = np.linspace(-0.999, -0.001, 99901)
    hp = np.sqrt(2)*g + 0.5
    idx = np.where(np.sign(hp[:-1]) != np.sign(hp[1:]))[0]
    return len(idx) == 1 and abs(g[idx[0]] + 1/(2*np.sqrt(2))) < 1e-3
def ode_leg():
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(20):
        Xv = rng.uniform(0.1, 3.0); xv = rng.uniform(0.0, 4.0); hh = 1e-3
        f = lambda z: np.tanh((z - Xv)/np.sqrt(2))
        fd2 = (f(xv + hh) - 2*f(xv) + f(xv - hh))/hh**2
        err = max(err, abs(fd2 - f(xv)*(f(xv)**2 - 1)))
        s0 = f(0.0); dp = (1 - s0**2)/np.sqrt(2)
        hv = s0/2 - dp
        err = max(err, abs(hv - (s0**2/np.sqrt(2) + s0/2 - 1/np.sqrt(2))))
    return err < 1e-5
record("corr_grid_sign_change", [bool(grid_leg())], role="corroborative")
record("corr_fd_ode_residual", [bool(ode_leg())], role="corroborative")

P("decide")
decide()
