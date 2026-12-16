"""Independent algebraic derivation; does not import the manuscript's simulation code."""
from pathlib import Path
import json
import sympy as S
R=Path(__file__).resolve().parent.parent
(R/'outputs').mkdir(exist_ok=True)
out={}

# Reconstruct the decaying Pöschl-Teller solution from an unknown quadratic.
t,beta=S.symbols('t beta',real=True)
a0,a1=S.symbols('a0 a1',real=True)
trial=t*t+a1*t+a0
def ode_polynomial(poly):
    return S.expand(-(1-t*t)**2*S.diff(poly,t,2)+(2*t+2*beta)*(1-t*t)*S.diff(poly,t)+(6*t*t-6)*poly)
sol=S.solve(S.Poly(ode_polynomial(trial),t).all_coeffs(),(a0,a1),dict=True)
assert len(sol)==1
poly=S.expand(trial.subs(sol[0]));assert ode_polynomial(poly)==0
# J=e^(-beta*u)poly(tanh u), u=(x-X)/sqrt(2), beta^2=4+2q^2.
s,r,u=S.symbols('s r u',real=True)
c=S.Rational(1,2);sstar=-1/(2*S.sqrt(2))
P=poly.subs(t,s)
den=S.expand(c*P-((1-s*s)*S.diff(P,s)-beta*P)/S.sqrt(2))
positive=S.Poly(S.expand(den.subs({s:sstar+u,beta:2+r})),u,r)
coeffs=positive.coeffs();assert all(v.is_positive is True for v in coeffs)
assert positive.as_expr().subs({u:0,r:0})==0
q0den=S.factor(den.subs(beta,2));assert S.simplify(q0den-(s+1)**2*(c+S.sqrt(2)*s))==0
height=-S.sqrt(2)*S.exp(beta*S.atanh(s))*(beta*beta-1)/(3*den)
H0=-S.sqrt(2)/((1-s*s)*(c+S.sqrt(2)*s))
# On -1<s<1, exp(2*atanh(s))=(1+s)/(1-s) by the real logarithm definition.
assert S.simplify(height.subs(beta,2).subs(S.exp(2*S.atanh(s)),(1+s)/(1-s))-H0)==0
# The wrong q-mass sign must not satisfy the same ODE identity.
wrong_mass=S.expand(ode_polynomial(poly)-2*(beta*beta-4)*poly)
assert wrong_mass!=0
out['finite_q']=dict(quadratic_solution={str(k):str(v) for k,v in sol[0].items()},
    boundary_denominator=str(den),positive_coefficients_after_s_shift=[str(v) for v in coeffs],
    positivity_domain='u=s-sstar >=0, r=beta-2>0; additionally s<=0 for the physical branch',
    height_response=str(height),uniform_response=str(H0),wrong_q_mass_rejected=True,
    fold_values=[dict(q=float(q),H=float(height.subs({s:sstar,beta:S.sqrt(4+2*q*q)}).evalf())) for q in (S.Rational(1,10),S.Rational(1,2),S.Integer(1))])

# An exact witness compares a real interval with actual finite periodic modes.
G=lambda q:q/(q*q+2)
continuous=S.simplify(G(S.sqrt(2)));discrete=max(G(S.Integer(1)),G(S.Integer(2)))
gap=S.simplify(continuous-discrete);assert gap.is_positive is True
out['discrete_witness']=dict(D=1,gamma=1,K=2,q0=1,N=2,q_star='sqrt(2)',
    continuous=str(continuous),discrete=str(discrete),strict_gap=str(gap),
    discrete_over_continuous=str(S.simplify(discrete/continuous)))

# Check the weak-drive expansion at the continuum optimum of the binding model.
a,b,xi,gamma,D0,eta,ell=S.symbols('a b xi gamma D0 eta ell',positive=True)
V=-a*S.exp(-ell/xi)+b*S.exp(-2*ell/xi)
leq=xi*S.log(2*b/a)
assert S.simplify(S.diff(V,ell).subs(ell,leq))==0
K=S.simplify(S.diff(V,ell,2).subs(ell,leq))
drive=D0*S.exp(-leq/xi);qstar=S.sqrt(K/gamma)
dx=S.simplify(drive/(gamma*qstar*qstar+K));slope=S.simplify(qstar*dx)
fraction=S.simplify(dx/xi)
controlled=S.simplify(slope.subs(D0,eta*a/xi))
assert S.simplify(fraction-D0*xi/(2*a))==0
assert S.limit(fraction,a,0,dir='+')==S.oo
assert S.limit(controlled,a,0,dir='+')==0
out['weak_drive']=dict(ell_equilibrium=str(leq),curvature=str(K),q_star=str(qstar),
    displacement_at_optimum=str(dx),displacement_over_decay_length=str(fraction),
    slope_at_fixed_D0=str(slope),controlled_protocol='D0=eta*a/xi, fixed eta much smaller than 1',
    slope_under_controlled_protocol=str(controlled),controlled_limit='0',
    scope='This identifies loss of control of the displacement linearization at fixed D0; it is not a computed nonlinear-film solution.')
ratio=S.simplify(S.diff(V,ell,3).subs(ell,leq)/K)
assert S.simplify(ratio+3/xi)==0
out['weak_drive']['cubic_derivative_over_curvature']=str(ratio)
out['weak_drive']['quadratic_to_linear_restoring_term_at_linear_displacement']=str(S.simplify(S.Abs(ratio)*dx/2))
(R/'outputs/wetting_limits.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))
