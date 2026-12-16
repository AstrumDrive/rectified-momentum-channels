"""Standalone mathematical calculation; no private service dependencies."""
import random
random.seed(20261027)
_obligations=[]
def leg(name,value,detail="",role="decisive"):
    print(name,value,role,detail)
    _obligations.append(value is True)
def decide():
    if not _obligations or not all(_obligations):
        raise AssertionError("A mathematical verification obligation is false or unresolved")
    print("All mathematical obligations hold")

import sys, random
from fractions import Fraction
import sympy as sp

def prog(s):
    print("PROGRESS:", s, flush=True)

checks = {}
def chk(name, ok):
    checks[name] = bool(ok)
    print("CHECK %s: %s" % (name, "OK" if ok else "FAIL"), flush=True)

try:
    import z3
except ImportError as e:
    print("OPERATIONAL ERROR: missing dependency z3: %s" % e, file=sys.stderr, flush=True)
    raise SystemExit(2)

# ---------------- L1: exact neighbour / pairwise differences ----------------
prog("L1 symbolic neighbour identity")
D, g, q0, u = sp.symbols('D gamma q0 u', positive=True)
n, a, b = sp.symbols('n a b', positive=True)
K = u * g * q0**2
def Gs(x):
    return D * x * q0 / (g * (x * q0)**2 + K)
res1 = sp.simplify((Gs(n + 1) - Gs(n)) * (g * q0) / D * (n**2 + u) * ((n + 1)**2 + u)
                   - (u - n * (n + 1)))
res1b = sp.simplify(Gs(n + 1) - Gs(n)
                    - D / (g * q0) * (u - n * (n + 1)) / ((n**2 + u) * ((n + 1)**2 + u)))
# pairwise generalisation: G_b - G_a = D/(g q0) (b-a)(u-ab)/((a^2+u)(b^2+u))
res1c = sp.simplify(Gs(b) - Gs(a)
                    - D / (g * q0) * (b - a) * (u - a * b) / ((a**2 + u) * (b**2 + u)))
L1 = (res1 == 0 and res1b == 0 and res1c == 0)
chk("L1_neighbour_identity", L1)
leg("L1_identity", L1, "residuals: %s, %s, %s" % (res1, res1b, res1c), role="decisive")

# ---------------- L2: ceiling characterisation ----------------
prog("L2 ceiling characterisation")
x = (sp.sqrt(1 + 4 * u) - 1) / 2
root_res = sp.simplify(x**2 + x - u)
mono_res = sp.expand((b * (b + 1) - a * (a + 1)) - (b - a) * (a + b + 1))
pos_res = sp.simplify((sp.sqrt(1 + 4 * u))**2 - 1 - 4 * u)  # sqrt(1+4u)^2 - 1 = 4u >0
# x>0 <=> sqrt(1+4u)>1 <=> 1+4u>1 (sqrt strictly increasing on [0,inf)); (1+4u)-1 = 4u is positive
_gap = sp.simplify((1 + 4 * u) - 1)
x_pos = (sp.simplify(_gap - 4 * u) == 0) and (_gap.is_positive is True)
L2 = (root_res == 0 and mono_res == 0 and pos_res == 0 and x_pos)
# x<=m <=> u<=m(m+1) and x>m-1 <=> u>(m-1)m for m>=1 (x>0, f increasing); check via z3 on y=x real
y, mm, uu = z3.Reals('y mm uu')
sv = z3.Solver()
sv.add(mm >= 1, y > 0, uu == y * y + y)
# monotonic equivalences (negation must be unsat)
sv.add(z3.Or(z3.And(y <= mm, uu > mm * (mm + 1)), z3.And(y > mm, uu <= mm * (mm + 1)),
              z3.And(y > mm - 1, uu <= (mm - 1) * mm), z3.And(y <= mm - 1, uu > (mm - 1) * mm)))
z3_raw = sv.check()
z3_countermodel = None
if z3_raw == z3.unsat:
    z3_L2 = True
elif z3_raw == z3.sat:
    z3_L2 = False
    z3_countermodel = str(sv.model())
    print("L2 z3 countermodel: %s" % z3_countermodel, flush=True)
else:
    z3_L2 = None
if L2 is False or z3_L2 is False:
    L2 = False
elif z3_L2 is None:
    L2 = None
else:
    L2 = bool(L2)
chk("L2_ceiling_characterisation", L2 is True)
leg("L2_ceiling", L2, "root residual %s; monotonic residual %s; z3 raw=%s countermodel=%s" % (root_res, mono_res, z3_raw, z3_countermodel),
    role="decisive")
if z3_L2 is None:
    print("OPERATIONAL ERROR: z3 returned unknown in L2 (indeterminate, not proof)", file=sys.stderr, flush=True)
    sys.exit(3)

# ---------------- L3: composition (z3, integers k,m,N and real u) ----------------
prog("L3 global maximiser proof")
def unsat(constraints):
    s = z3.Solver()
    s.add(*constraints)
    r = s.check()
    return True if r == z3.unsat else (False if r == z3.sat else None)

k, m, N = z3.Ints('k m N')
U = z3.Real('U')
km = lambda p, q: z3.ToReal(p * q)
base = [m >= 1, k >= 1, k <= N, km(m - 1, m) < U, U <= km(m, m + 1)]
# Case N >= m : s = m. k<m => U > k m (G_k<G_m); k>m => U <= m k (G_k<=G_m)
caseA = unsat(base + [N >= m, z3.Or(z3.And(k < m, U <= km(k, m)), z3.And(k > m, U > km(m, k)))])
# tie structure: k>m+1 => U < m k strictly; k=m+1 with U=m(m+1) gives equality
caseA2 = unsat(base + [N >= m, k > m + 1, U >= km(m, k)])
# Case N < m : s = N, k<N => U > k N
caseB = unsat(base + [N < m, k < N, U <= km(k, N)])
# clipping endpoints: N>=2: s=1 <=> u<=2 ; s=N <=> u>N(N-1)
j_ = z3.Int('j')
ends_ok = unsat([N >= 2, m >= 1, km(m - 1, m) < U, U <= km(m, m + 1),
                 z3.Or(z3.And(z3.If(N < m, N, m) == 1, U > 2),
                       z3.And(z3.If(N < m, N, m) != 1, U <= 2))])
endN_ok = unsat([N >= 2, m >= 1, km(m - 1, m) < U, U <= km(m, m + 1),
                 z3.Or(z3.And(z3.If(N < m, N, m) == N, U <= km(N, N - 1)),
                       z3.And(z3.If(N < m, N, m) != N, U > km(N, N - 1)))])
L3_parts = [caseA, caseA2, caseB, ends_ok, endN_ok]
if any(p is None for p in L3_parts):
    L3 = None
else:
    L3 = all(L3_parts)
chk("L3_global_max", L3 is True)
leg("L3_composition", (L3 and L1 and L2) if L3 is not None else None,
    "caseA=%s caseA2=%s caseB=%s ends=%s %s" % (caseA, caseA2, caseB, ends_ok, endN_ok), role="decisive")

# ---------------- Corroborative exact scans ----------------
prog("exact rational scans")
def Gq(nn, Dv, gv, Kv, qv):
    return Dv * nn * qv / (gv * (nn * qv)**2 + Kv)
def jexact(uv):
    mval = 1
    while uv > mval * (mval + 1):
        mval += 1
    return mval
def nsel(uv, Nv):
    return min(Nv, max(1, jexact(uv)))
def smallest_argmax(Dv, gv, Kv, qv, Nv):
    vals = [Gq(i, Dv, gv, Kv, qv) for i in range(1, Nv + 1)]
    best = max(vals)
    return vals.index(best) + 1

witness = None
random.seed(12345)
ceil_ok = True
for mv in range(1, 31):
    for eps in (Fraction(1, 7), Fraction(1), 2 * mv - Fraction(1, 3)):
        if not (0 < eps < 2 * mv):
            continue
        for uv in (mv * (mv + 1) - eps, Fraction(mv * (mv + 1)), mv * (mv + 1) + eps):
            if uv <= 0:
                continue
            # cross-check exact ceiling
            ur = sp.Rational(uv.numerator, uv.denominator)
            jsym = int(sp.ceiling((sp.sqrt(1 + 4 * ur) - 1) / 2))
            if jsym != jexact(uv):
                ceil_ok = False
            for Nv in (1, mv, mv + 1, mv + 5):
                gv = Fraction(random.randint(1, 9), random.randint(1, 9))
                qv = Fraction(random.randint(1, 9), random.randint(1, 9))
                Dv = Fraction(random.randint(1, 9), random.randint(1, 9))
                Kv = uv * gv * qv * qv
                if smallest_argmax(Dv, gv, Kv, qv, Nv) != nsel(uv, Nv):
                    witness = (Dv, gv, Kv, qv, Nv)
# random scans
for _ in range(2000):
    Dv, gv, qv = [Fraction(random.randint(1, 20), random.randint(1, 20)) for _ in range(3)]
    Kv = Fraction(random.randint(1, 3000), random.randint(1, 20))
    Nv = random.randint(1, 40)
    uv = Kv / (gv * qv * qv)
    if smallest_argmax(Dv, gv, Kv, qv, Nv) != nsel(uv, Nv):
        witness = (Dv, gv, Kv, qv, Nv)
chk("exact_scan_no_counterexample", witness is None)
chk("ceiling_crosscheck", ceil_ok)
if witness is not None:
    leg("exact_counterexample", False, "witness (D,gamma,K,q0,N)=%s" % (witness,), role="decisive")
else:
    leg("exact_scan", True, "no counterexample in exact rational scans", role="corroborative")
leg("ceiling_sympy_vs_integer", ceil_ok, "sympy ceiling vs integer logic", role="corroborative")

# limit/degenerate: N=1 always selects 1
chk("N1_degenerate", all(nsel(Fraction(random.randint(1, 500), random.randint(1, 9)), 1) == 1 for _ in range(100)))
leg("N1", all(nsel(Fraction(i, 3), 1) == 1 for i in range(1, 60)), "N=1 selects 1", role="corroborative")

decide()