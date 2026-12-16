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

# Analytic certificate (recorded as comments, with the executed checks below):
# (1) Local uniform convergence of P on compacts K in C^x with |w| in [a0,a1], n>=1:
#     |rho^{2n} w| + |rho^{2n}/w| <= rho^{2n}(a1+1/a0), a summable geometric sequence
#     (Sum_n rho^{2n} = rho^2/(1-rho^2)). So prod(1-u_n) converges uniformly on K (Weierstrass).
#     The factors vanish only at w=1, w=rho^{-2n} (1-rho^{2n}w) and w=rho^{2n} (1-rho^{2n}/w),
#     so the zero set is {rho^{2j}: j in Z}. The contour moduli r, rho/r, rho r, 1/r avoid it,
#     because they lie in (rho^2,1) or (1,rho^-2).
# (2) Initial double sum: for rho^2<s<1, -log|1-u| = Re Sum_k u^k/k with |u|<1. The absolute double sum is
#     Sum_n Sum_k |u_n|^k/k = Sum_n -log(1-|u_n|), with |u_n| in {rho^{2n}s, rho^{2n}/s} <= a := rho^2/s < 1.
#     Using -log(1-t) <= t/(1-a) for 0<=t<=a<1, it is bounded by (s+1/s)*rho^2/((1-a)*(1-rho^2)) < inf, plus -log(1-s).
#     Fubini applies, and summing the geometric series in n gives the coefficient C_k(s)/k.
# (3) M-test: |C_k(s)/k| <= 2 b^k/(k(1-rho^2)) with b = max(r, rho/r) < 1, so the Fourier series
#     converges absolutely and uniformly in theta, and termwise integration is justified.
# (4) The inversion identity passes to the limit N->oo because both sides converge locally uniformly.
import sys, random, math
import sympy as sp
import mpmath as mp
from z3 import Real, Solver, And, Not, unsat

def prog(s): print("PROGRESS", s, flush=True)

def exact_zero(expr, pts=()):
    """True: simplifies to exact 0. False: exact RATIONAL nonzero value at a verified domain point.
    None: undecided (never a float witness)."""
    s = sp.simplify(sp.together(expr))
    if s == 0:
        return True
    for pt in pts:
        v = sp.simplify(expr.subs(pt))
        if isinstance(v, sp.Rational) and v != 0:
            return False
    return None

def z3_valid(hyps, concl):
    sv = Solver(); sv.add(hyps); sv.add(Not(concl))
    return True if sv.check() == unsat else None   # sat = failed proof route, not a refutation

def allT(*vals):
    if any(v is False for v in vals): return False
    return True if all(v is True for v in vals) else None

def rec(name, val, detail, role="decisive"):
    tag = "OK" if val is True else ("FAIL" if val is False else "UNDECIDED")
    print(f"CHECK {name}: {tag}  [{detail}]", flush=True)
    leg(name, val, detail, role=role)

rho, r, th, w, n_ = sp.symbols('rho r theta w n', positive=True)
R_s, phi = sp.symbols('R phi', positive=True)
k = sp.Symbol('k', positive=True, integer=True)
m = sp.Symbol('m', positive=True, integer=True)
j = sp.Symbol('j', integer=True)
q, N, t_, S, Q, s = sp.symbols('q N t S Q s', positive=True)
Rat = sp.Rational
PTS = [{rho: Rat(2, 5), r: Rat(3, 4)}, {rho: Rat(1, 5), r: Rat(1, 2)}, {rho: Rat(1, 2), r: Rat(9, 10)}]
assert all(0 < p[rho] < p[r] < 1 for p in PTS)   # every exact witness lies in the domain 0<rho<r<1

# ---------------- Leg A: product algebra ----------------
prog("A: product algebra")
def PN(wv, n=4):
    e = (1 - wv)
    for i in range(1, n + 1):
        e *= (1 - rho**(2*i)*wv)*(1 - rho**(2*i)/wv)
    return e
term = lambda wv: (1 - rho**(2*n_)*wv)*(1 - rho**(2*n_)/wv)
wp = [{w: Rat(3, 2), rho: Rat(2, 5), n_: 2}]
inv_term = exact_zero(term(1/w) - term(w), wp)          # n-th factor pair invariant => any N
inv_first = exact_zero((1 - 1/w) + (1 - w)/w, wp)        # (1-1/w) = -(1/w)(1-w)
rec("A_inversion_general_N", allT(inv_term, inv_first,
    exact_zero(PN(1/w, 4) + PN(w, 4)/w, wp), exact_zero(PN(1/w, 2) + PN(w, 2)/w, wp)),
    "P_N(1/w) = -P_N(w)/w for symbolic N (factor pair invariance) and explicit N=2,4; limit N->oo")
# geometric sum with q=exp(-t), t>0 covers every 0<q<1; q^N -> 0 via limit of exp(-tN)
SN = q*(1 - q**N)/(1 - q)
ok1 = exact_zero(SN - SN.subs(N, N - 1) - q**N, [{q: Rat(1, 3), N: 5}])
ok2 = exact_zero(SN.subs(N, 1) - q, [{q: Rat(1, 3)}])
lim0 = sp.limit(sp.exp(-t_*N), N, sp.oo) == 0
limS = sp.simplify(sp.limit(SN.subs(q, sp.exp(-t_)), N, sp.oo) - sp.exp(-t_)/(1 - sp.exp(-t_))) == 0
rec("A_geometric_sum", allT(ok1, ok2, True if (lim0 and limS) else None),
    "sum_{n>=1} q^n = q/(1-q) for all 0<q<1 (q=e^{-t}, t>0 symbolic; q^N->0)")
coef = S*(1 + Q/(1 - Q)) + Q/S/(1 - Q)    # S=s^k, Q=rho^{2k}; Sum_n Q^n = Q/(1-Q)
Ck_SQ = (S + Q/S)/(1 - Q)
rec("A_fourier_coeff", exact_zero(coef - Ck_SQ, [{S: Rat(3, 4), Q: Rat(4, 25)}]),
    "coefficient of cos(k phi)/k in -log|P(s e^{i phi})| equals C_k(s)")
# log inequality -log(1-t) <= t/(1-a), 0<=t<=a<1: g(t)=t/(1-a)+log(1-t), g(0)=0, g'>=0
a_l, tt = sp.symbols('a_l tt', positive=True)
g = tt/(1 - a_l) + sp.log(1 - tt)
dg_ok = exact_zero(sp.diff(g, tt) - (1/(1 - a_l) - 1/(1 - tt)), [{a_l: Rat(1, 2), tt: Rat(1, 3)}])
ta, aa = Real('ta'), Real('aa')
dg_sign = z3_valid(And(ta >= 0, ta <= aa, aa < 1), (1 - ta) - (1 - aa) >= 0)
rec("A_log_inequality", allT(dg_ok, dg_sign, exact_zero(g.subs(tt, 0), [{a_l: Rat(1, 2)}])),
    "g'(t)=1/(1-a)-1/(1-t)>=0 on [0,a], g(0)=0 => -log(1-t)<=t/(1-a)")
R_, S_, Q_, Rr = Real('rho'), Real('s'), Real('Q'), Real('r')
dom = And(R_ > 0, R_ < 1, S_ > R_*R_, S_ < 1, Q_ > 0, Q_ <= R_*R_)
rec("A_fubini_Qs_lt_1", z3_valid(dom, Q_*S_ < 1), "rho^{2n} s < 1, n>=1, s in (rho^2,1)")
rec("A_fubini_Q_over_s_lt_1", z3_valid(dom, Q_ < S_), "rho^{2n}/s < 1, n>=1, s in (rho^2,1)")
rec("A_fubini_a_lt_1", z3_valid(dom, R_*R_ < S_), "a=rho^2/s<1 so the log bound applies")
dom2 = And(R_ > 0, R_ < Rr, Rr < 1)
mods = [And(Rr > R_*R_, Rr < 1), And(R_ > R_*R_*Rr, R_ < Rr),    # r ; rho/r (cleared denominator r>0)
        And(R_*Rr > R_*R_, R_*Rr < 1), And(Rr < 1, R_*R_ < Rr)]  # rho r ; 1/r in (1, rho^-2)
rec("A_moduli_zero_free", allT(*[z3_valid(dom2, c) for c in mods]),
    "r, rho/r, rho r in (rho^2,1) and 1/r in (1,rho^-2): contours avoid zeros rho^{2j}")
Qs = Real('Qs')
rec("A_rho2k_le_rho2", z3_valid(And(R_ > 0, R_ < 1, Qs > 0, Qs <= R_*R_), Qs*R_*R_ <= R_*R_),
    "induction step rho^{2(k+1)}=rho^{2k} rho^2 <= rho^2 (base k=1 equality)")

# ---------------- Leg B: phases and mode assembly ----------------
prog("B: phase assignments and mode assembly")
z = R_s*sp.exp(sp.I*th)
al = sp.I*r
pe = lambda sg: sp.exp(sp.I*th)*sp.exp(sg*sp.I*sp.pi/2)
ph_pts = [{R_s: Rat(1, 2), r: Rat(3, 4), th: Rat(7, 5)}]
ph = [exact_zero(z/al - (R_s/r)*pe(-1), ph_pts), exact_zero(z*(-al) - (R_s*r)*pe(-1), ph_pts),
      exact_zero(z/(-al) - (R_s/r)*pe(+1), ph_pts), exact_zero(z*al - (R_s*r)*pe(+1), ph_pts)]
rec("B_phase_assignments", allT(*ph),
    "z/alpha->(R/r)e^{i(th-pi/2)}, z abar->rR e^{i(th-pi/2)}, z/abar->(R/r)e^{i(th+pi/2)}, z alpha->rR e^{i(th+pi/2)}")
# inversion: |P((1/r)e^{i phi})| = (1/r)|P(r e^{-i phi})| (w=r e^{-i phi}), |P(conj w)|=|P(w)| (real coefficients)
# => L(1/r,phi) = -log r + L(r,phi); L is even in phi (cos(k phi)). Constants cancel in F_1.
Lm, Lp, c0 = sp.symbols('Lm Lp c0', real=True)
cancel1 = exact_zero(((Lm + c0) + Lm - (Lp + c0) - Lp) - 2*(Lm - Lp), [{Lm: 1, Lp: 2, c0: 3}])
even = exact_zero(sp.cos(-k*phi) - sp.cos(k*phi), [{k: 2, phi: Rat(1, 3)}])
rec("B_inversion_constant_cancel", allT(cancel1, even),
    "F_1 = 2[L(r,th-pi/2)-L(r,th+pi/2)]: log(1/r) cancels; L even in phi")
x, y = sp.symbols('x y', real=True)   # x=k theta, y=k pi/2
trig = exact_zero(sp.expand_trig(sp.cos(x - y) - sp.cos(x + y) - 2*sp.sin(x)*sp.sin(y)), [{x: Rat(1, 2), y: Rat(2, 3)}])
C1, C2, C3 = sp.symbols('C1 C2 C3')
dc = sp.cos(x - y) - sp.cos(x + y)
modeF1 = -(1/k)*(2*C1)*dc            # F_1: moduli (1/r -> r) and r, each twice
modeFr = -(1/k)*(C2 + C3)*dc         # F_rho: moduli rho/r and rho r once each
claim = -4*sp.sin(y)*sp.sin(x)/k*(C1 - (C2 + C3)/2)
asm = exact_zero(sp.expand_trig(modeF1 - modeFr - claim), [{C1: 2, C2: 3, C3: 5, x: Rat(1, 2), y: Rat(2, 3), k: 3}])
rec("B_trig_and_assembly", allT(trig, asm), "cos(x-y)-cos(x+y)=2 sin x sin y; F1-Frho mode = -4 sin(k pi/2) sin(k th)/k [C_k(r)-(C_k(rho/r)+C_k(rho r))/2]")
a_, p_ = sp.symbols('a p', positive=True)   # a=r^k, p=rho^k
Cf = lambda Sx: (Sx + p_**2/Sx)/(1 - p_**2)   # C_k(s) with S=s^k
d_ap = Cf(a_) - (Cf(p_/a_) + Cf(p_*a_))/2 - (a_ - p_/a_)/(1 + p_)
v2 = exact_zero(d_ap, [{a_: Rat(3, 4), p_: Rat(2, 5)}])
link = allT(exact_zero(sp.expand_power_base((rho/r)**k - rho**k/r**k, force=True), [dict(PTS[0], k=3)]),
            exact_zero(sp.expand_power_base((rho*r)**k - rho**k*r**k, force=True), [dict(PTS[0], k=3)]))
Ck = lambda sv: (sv**k + rho**(2*k)*sv**(-k))/(1 - rho**(2*k))
v1 = exact_zero(sp.expand_power_base(Ck(r) - (Ck(rho/r) + Ck(rho*r))/2 - (r**k - (rho/r)**k)/(1 + rho**k), force=True),
                [dict(p, k=kk) for p in PTS for kk in (1, 2, 3)])
rec("B_radial_cancellation_symbolic_k", False if (v1 is False or v2 is False) else allT(v2, link),
    f"algebraic (a=r^k,p=rho^k) identity {v2}; powers (rho/r)^k=p/a, (rho r)^k=p a {link}; direct form {v1}")
vals = []
for kk in range(1, 11):
    for p in PTS:
        rr, pp = p[r], p[rho]
        Cn = lambda sv: (sv**kk + pp**(2*kk)*sv**(-kk))/(1 - pp**(2*kk))
        vals.append(sp.nsimplify(Cn(rr) - (Cn(pp/rr) + Cn(pp*rr))/2 - (rr**kk - (pp/rr)**kk)/(1 + pp**kk)) == 0)
rec("B_radial_cancellation_k1_10", True if all(vals) else False, "exact rationals, 3 admissible pairs, k=1..10")
# even k: sin(j pi)=0; odd k=2m-1: induction sin((2m+1)pi/2) = -sin((2m-1)pi/2), base sin(pi/2)=1
yy = sp.Symbol('yy', real=True)
step = exact_zero(sp.expand_trig(sp.sin(yy + sp.pi)) + sp.sin(yy), [{yy: Rat(1, 3)}])
ev = sp.simplify(sp.sin(2*j*sp.pi/2)) == 0
rec("B_even_vanish_odd_sign", True if (ev and step is True and sp.sin(sp.pi/2) == 1
    and sp.simplify(sp.sin((2*m - 1)*sp.pi/2) + sp.cos(m*sp.pi)) == 0) else (False if step is False else None),
    "sin(j pi)=0; sin((2m-1)pi/2)=(-1)^{m+1} for all integer m>=1 (recurrence + closed form)")

# ---------------- Leg C: convergence and integration ----------------
prog("C: convergence and integration")
b_ = Real('b')
base = And(R_ > 0, R_ < Rr, Rr < 1)
def case_concl():
    return And(b_ > 0, b_ < 1, Rr <= b_, R_*R_ <= b_*Rr,        # s=r : s<=b, rho^2/s<=b
               R_ <= b_*Rr, Rr <= b_,                            # s=rho/r : s<=b, rho^2/s = rho*r <= b
               R_*Rr <= b_, R_ <= b_*Rr)                         # s=rho r : s<=b, rho^2/s = rho/r <= b
rec("C_case1_b_eq_r", z3_valid(And(base, Rr*Rr >= R_, b_ == Rr), case_concl()), "case r>=rho/r: b=r; max(s,rho^2/s)<=b<1")
rec("C_case2_b_eq_rho_over_r", z3_valid(And(base, Rr*Rr < R_, b_*Rr == R_), case_concl()), "case r<rho/r: b=rho/r; max(s,rho^2/s)<=b<1")
rec("C_b_lt_1", z3_valid(base, And(Rr < 1, R_ < Rr)), "r<1 and rho/r<1")
Qk = Real('Qk')
rec("C_denominator_bound", z3_valid(And(R_ > 0, R_ < 1, Qk > 0, Qk <= R_*R_), 1 - Qk >= 1 - R_*R_),
    "1-rho^{2k} >= 1-rho^2 => |C_k(s)/k| <= 2 b^k/(k(1-rho^2)) (M-test, termwise integration)")
powlink = exact_zero(sp.expand_power_base((rho**2/s)**k - rho**(2*k)*s**(-k), force=True), [{rho: Rat(1, 2), s: Rat(3, 4), k: 3}])
rec("C_power_split", powlink, "(rho^2/s)^k = rho^{2k} s^{-k}, so rho^{2k}s^{-k} <= (rho^2/s)^k <= b^k")
Fk = -sp.cos(k*th)/k
int_ok = allT(exact_zero(sp.diff(Fk, th) - sp.sin(k*th), [{k: 3, th: Rat(1, 2)}]))
odd_ok = sp.simplify(sp.cos(sp.pi*(2*m - 1)) + 1) == 0 and sp.simplify(sp.cos(2*j*sp.pi) - 1) == 0
rec("C_integral_sin", True if (int_ok is True and odd_ok) else None,
    "int_0^pi sin(k th)=(1-cos(k pi))/k: =2/k for odd k=2m-1, =0 for even k")
sg, K_, pp_ = sp.symbols('sigma K p', positive=True)   # sigma=(-1)^{m+1} (sigma^2=1), K=2m-1
Dap = (a_ + p_**2/a_ - p_*(a_ + 1/a_))/(1 - p_**2)
c_k = -4*sg/K_*Dap
U_rec_term = -sp.Rational(1, 4)/sp.pi**2*c_k*(2/K_)
U_ser_term = 2/sp.pi**2*sg/(K_**2*(1 + p_))*(a_ - p_/a_)
sym_ok = exact_zero(U_rec_term - U_ser_term, [{sg: -1, K_: 3, a_: Rat(3, 4), p_: Rat(2, 5)}])
final_ok = []
for mm in range(1, 9):
    for pt in PTS:
        rr, pp = pt[r], pt[rho]; kq = 2*mm - 1
        Dq = (rr**kq + pp**(2*kq)*rr**(-kq) - pp**kq*(rr**kq + rr**(-kq)))/(1 - pp**(2*kq))
        ut = -Rat(1, 4)/sp.pi**2*(-4*(-1)**(mm + 1)/sp.Integer(kq)*Dq)*Rat(2, kq)
        us = 2/sp.pi**2*(-1)**(mm + 1)/(kq**2*(1 + pp**kq))*(rr**kq - (pp/rr)**kq)
        final_ok.append(sp.simplify(ut - us) == 0)
rec("C_final_term_identity", False if (sym_ok is False or not all(final_ok)) else sym_ok,
    "-(1/4pi^2)*(coefficient*int sin) == U_series term; symbolic (a,p,K,sigma) and exact m=1..8 on 3 pairs")

# ---------------- Leg D: corroboration (mpmath, 30 digits) ----------------
prog("D: numerical corroboration")
mp.mp.dps = 30
def logabsP(wc, Nn, rh):
    t = mp.log(abs(1 - wc))
    for n in range(1, Nn + 1):
        q2 = rh**(2*n)
        t += mp.log(abs(1 - q2*wc)) + mp.log(abs(1 - q2/wc))
    return t
def Fm(R, theta, rh, rr, Nn):
    zc = R*mp.e**(1j*theta); a0 = 1j*rr; ab = -1j*rr
    return logabsP(zc/a0, Nn, rh) + logabsP(zc*ab, Nn, rh) - logabsP(zc/ab, Nn, rh) - logabsP(zc*a0, Nn, rh)
def corr(rh, rr):
    rh, rr = mp.mpf(rh), mp.mpf(rr)
    Nn = int(mp.ceil(33*mp.log(10)/(-2*mp.log(rh)))) + 2
    bb = max(rr, rh/rr); K = int(mp.ceil(36*mp.log(10)/(-mp.log(bb)))) + 2
    f = lambda th_: Fm(1, th_, rh, rr, Nn) - Fm(rh, th_, rh, rr, Nn)
    Urec = -(1/(4*mp.pi**2))*mp.quad(f, [mp.pi*i/4 for i in range(5)])
    Userie = 2/mp.pi**2*mp.fsum((-1)**(mm + 1)/((2*mm - 1)**2*(1 + rh**(2*mm - 1)))*(rr**(2*mm - 1) - (rh/rr)**(2*mm - 1)) for mm in range(1, K//2 + 2))
    rg = random.Random(3); dmax = mp.mpf(0)
    for _ in range(3):
        tt_ = mp.mpf(rg.uniform(0.05, 3.09))
        Sx = -4*mp.fsum((-1)**(mm + 1)*(rr**(2*mm - 1) - (rh/rr)**(2*mm - 1))/((2*mm - 1)*(1 + rh**(2*mm - 1)))*mp.sin((2*mm - 1)*tt_) for mm in range(1, K//2 + 2))
        dmax = max(dmax, abs(f(tt_) - Sx))
    return Urec, Userie, dmax
allok = True
for (rh, rr) in [("0.2", "0.5"), ("0.5", "0.9"), ("0.05", "0.1"), ("0.7", "0.75")]:
    prog(f"D pair rho={rh} r={rr}")
    Ur, Us, dm = corr(rh, rr)
    good = abs(Ur - Us) < mp.mpf("1e-20") and dm < mp.mpf("1e-20")
    print(f"  U_rec={mp.nstr(Ur,25)} U_series={mp.nstr(Us,25)} |diff|={mp.nstr(abs(Ur-Us),3)} Fourier max err={mp.nstr(dm,3)}", flush=True)
    allok = allok and good
rec("D_numeric_corroboration", True if allok else False, "quadrature vs series and pointwise Fourier, tol 1e-20 (non-gating)", role="corroborative")

decide()