"""Unpatterned film stability and two-layer thermocapillary transport."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh_tridiagonal
import sympy as sp

def stability(p0):
    x=np.linspace(0,8,257)
    profile=np.tanh(x/np.sqrt(2)+np.arctanh(p0))
    sol=solve_bvp(lambda x,y: np.vstack((y[1],y[0]**3-y[0])),
                  lambda a,b: np.array([a[1]-.5*a[0]-.75,b[0]-1]),
                  x,np.vstack((profile,(1-profile**2)/np.sqrt(2))),tol=1e-9,max_nodes=8000)
    assert sol.success,sol.message
    p,w=sol.sol(0)
    B=w*(w/2-p*(p*p-1))
    xx=np.linspace(0,8,4001)
    P,W=sol.sol(xx)
    assert min(W)>0 and np.max(abs(W**2-(1-P**2)**2/2-W[-1]**2))<1e-9
    test=B+np.trapezoid(W**2,xx)/64
    # Linear elements, lumped mass, Robin term at x=0, v(8)=0.
    eigen=[]
    for N in (400,800,1600):
        dx=8/N
        diag=2/dx**2+3*sol.sol(np.arange(N)*dx)[0]**2-1
        diag[0]+=1/dx
        off=-np.ones(N-1)/dx**2
        off[0]*=np.sqrt(2)
        eigen.append(eigh_tridiagonal(diag,off,select='i',select_range=(0,1),eigvals_only=True).tolist())
    if p0>-.3:
        assert -.101<p<-.099 and B>.174 and eigen[-1][0]>0
    else:
        assert -.608<p<-.606 and test<0 and eigen[-1][0]<0<eigen[-1][1]
    return dict(wall_value=p,B=B,trial_form=test,eigenvalues=eigen)

def flux_identity():
    H,h,n,m=sp.symbols('H h n m',positive=True)
    z,r,s,t,g,k=sp.symbols('z r s t g k')
    uw=((s+t-h*k)*z+g*(z*z/2-H*z))/n
    up=uw.subs(z,H)+(t*r+k*(r*r/2-h*r))/m
    for residual in [uw.subs(z,0),uw.subs(z,H)-up.subs(r,0),
                     n*uw.diff(z).subs(z,H)-m*up.diff(r).subs(r,0)-s,
                     m*up.diff(r).subs(r,h)-t,n*uw.diff(z,2)-g,m*up.diff(r,2)-k]:
        assert sp.simplify(residual)==0
    Q=sp.Matrix([sp.integrate(uw,(z,0,H)),sp.integrate(up,(r,0,h))])
    M=sp.Matrix([[H**3/(3*n),h*H**2/(2*n)],[h*H**2/(2*n),h*h*H/n+h**3/(3*m)]])
    F=sp.Matrix([H**2*(s+t)/(2*n),h*H*(s+t)/n+h*h*t/(2*m)])
    assert (Q-F+M*sp.Matrix([g,k])).applyfunc(sp.simplify)==sp.zeros(2,1)
    assert sp.expand(M.det()).is_positive

def transport(N,phase,amplitude=.01):
    # SI units. Pentane viscosity: Kidnay & Parrish (2006), Table B.7, Eq. 101.
    T=318.15
    m=np.exp(-53.509+1836.6/T+7.1409*np.log(T)-1.9627e-5*T*T)
    n,H,h0=.000596,1e-6,1e-8
    x=2*np.pi*np.arange(N)/N
    h=h0*(1+amplitude*np.cos(x))
    gradient=.1*np.cos(x+phase)
    s,t=.0438e-3*gradient,.0970e-3*gradient
    M=np.empty((N,2,2))
    M[:,0,0]=H**3/(3*n)
    M[:,0,1]=M[:,1,0]=h*H**2/(2*n)
    M[:,1,1]=h*h*H/n+h**3/(3*m)
    F=np.column_stack((H**2*(s+t)/(2*n),h*H*(s+t)/n+h*h*t/(2*m)))
    R=np.linalg.inv(M)
    Q=np.linalg.solve(R.mean(axis=0),(R@F[:,:,None]).mean(axis=0)[:,0])
    g=(R@(F-Q)[:,:,None])[:,:,0]
    assert np.max(abs(g.mean(axis=0))/np.max(abs(g),axis=0))<1e-11
    return float(Q[1]/h0)

if __name__=='__main__':
    flux_identity()
    u=[transport(N,0) for N in (64,256,4096)]
    assert np.ptp(u)<1e-20 and -1.195e-10<u[-1]<-1.194e-10
    assert abs(transport(256,np.pi/2))<1e-20 and abs(transport(256,0,0))<1e-20
    assert abs(transport(256,np.pi)+u[-1])<1e-20
    data=dict(profiles=[stability(v) for v in (-.10,-.607)],pentane_speed_m_per_s=u)
    target=Path(__file__).resolve().parents[1]/'outputs/film_checks.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(data,indent=2)+'\n')
    print(data)
