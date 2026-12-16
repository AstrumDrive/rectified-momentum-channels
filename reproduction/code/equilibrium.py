"""Stationary wall branch, parameterized by the wall value, not relaxation time."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar

def fixed_wall(s, nx=481, length=24., c=.5, tol=1e-9):
    x=np.linspace(0,length,nx); dx=x[1]-x[0]
    shift=-np.sqrt(2)*np.arctanh(s)
    phi=np.tanh((x-shift)/np.sqrt(2)); phi[0]=s; phi[-1]=1.
    for iteration in range(40):
        u=phi[1:-1]
        residual=(phi[2:]-2*u+phi[:-2])/dx**2-u*(u*u-1)
        if np.max(abs(residual))<tol: break
        matrix=np.zeros((3,nx-2)); matrix[0,1:]=1/dx**2; matrix[2,:-1]=1/dx**2
        matrix[1]=-2/dx**2-(3*u*u-1)
        phi[1:-1]+=solve_banded((1,1),matrix,-residual)
    else: raise RuntimeError('Stationary profile did not meet the residual tolerance')
    h=c*s-(phi[1]-s)/dx+dx/2*s*(s*s-1)
    # Differentiate the stationary interior equations with respect to s.
    matrix=np.zeros((3,nx-2)); matrix[0,1:]=1/dx**2; matrix[2,:-1]=1/dx**2
    matrix[1]=-2/dx**2-(3*phi[1:-1]**2-1)
    rhs=np.zeros(nx-2); rhs[0]=-1/dx**2
    sensitivity=np.r_[1.,solve_banded((1,1),matrix,rhs),0.]
    hp=c-(sensitivity[1]-1)/dx+dx/2*(3*s*s-1)
    i=int(np.searchsorted(phi,0))-1
    if 0<=i<nx-1:
        a,b=phi[i:i+2]; da,db=sensitivity[i:i+2]
        X=x[i]-dx*a/(b-a)
        Xs=-dx*(da*(b-a)-a*(db-da))/(b-a)**2
    else: X=0.; Xs=0.
    boundary_res=2*(phi[1]-phi[0])/dx**2-2*c*phi[0]/dx+2*h/dx-phi[0]*(phi[0]**2-1)
    return dict(s=float(s),h=float(h),X=float(X),dhds=float(hp),chi=float(abs(Xs/hp)),
        residual=float(max(np.max(abs(residual)),abs(boundary_res))),phi=phi,x=x)

def branch(nx=481):
    optimum=minimize_scalar(lambda s:fixed_wall(s,nx)['h'],bounds=(-.5,-.2),method='bounded',options={'xatol':1e-10})
    if not optimum.success: raise RuntimeError('Fold search failed')
    fold=fixed_wall(optimum.x,nx)
    values=np.r_[fold['s']+np.geomspace(.003,.12,45),np.linspace(fold['s']+.125,-.03,35)]
    rows=[{k:v for k,v in fixed_wall(s,nx).items() if k not in ('phi','x')} for s in values]
    return {k:v for k,v in fold.items() if k not in ('phi','x')},rows
