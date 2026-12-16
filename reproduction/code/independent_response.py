"""Continuum 1D boundary-value response. No import from the 2D flow solver."""
import numpy as np
from scipy.integrate import solve_bvp, simpson
from scipy.optimize import brentq

def coefficients(h0=-.75, q=2*np.pi/16, length=8., c=.5, zeta=.2):
    x=np.linspace(0,length,301)
    s=(-c+np.sqrt(c*c+2*np.sqrt(2)*(h0+1/np.sqrt(2))))/np.sqrt(2)
    shift=-np.sqrt(2)*np.arctanh(s)
    P=np.tanh((x-shift)/np.sqrt(2)); Px=(1-P*P)/np.sqrt(2)
    base=solve_bvp(lambda x,z:np.vstack([z[1],z[0]*(z[0]**2-1)]),
        lambda a,b:np.array([a[1]-c*a[0]+h0,b[0]-1]),x,np.vstack([P,Px]),tol=1e-9,max_nodes=15000)
    if not base.success: raise RuntimeError(base.message)
    response=solve_bvp(lambda x,z:np.vstack([z[1],(q*q+3*base.sol(x)[0]**2-1)*z[0]]),
        lambda a,b:np.array([a[1]-c*a[0]+1,b[0]]),x,np.zeros((2,len(x))),tol=1e-9,max_nodes=15000)
    C=3/(2*np.sqrt(2))
    pressure=solve_bvp(lambda x,z:np.vstack([z[1],q*q*z[0]-q*C*base.sol(x)[1]**2]),
        lambda a,b:np.array([a[1],b[1]]),x,np.zeros((2,len(x))),tol=1e-9,max_nodes=15000)
    if not response.success or not pressure.success: raise RuntimeError('Response BVP failed')
    uniform=solve_bvp(lambda x,z:np.vstack([z[1],(3*base.sol(x)[0]**2-1)*z[0]]),
        lambda a,b:np.array([a[1]-c*a[0]+1,b[0]]),x,np.zeros((2,len(x))),tol=1e-9,max_nodes=15000)
    if not uniform.success:raise RuntimeError('Uniform height-response BVP failed')
    X=brentq(lambda z:base.sol(z)[0],0,length)
    slope=base.sol(X)[1]
    xx=np.linspace(0,length,12001)
    P,Px=base.sol(xx); E,Ex=response.sol(xx); a=pressure.sol(xx)[0]
    rho=(1+P)/2; N=simpson(rho,x=xx)
    kernel=C*Px*Px-q*a
    Mh=simpson(2*C*rho*Px*Ex+.5*E*kernel,x=xx)/(zeta*N)
    Mdrag=-simpson(rho*kernel,x=xx)/(zeta*N)
    return dict(Mh=float(Mh),Mdrag=float(Mdrag),N=float(N),h0=h0,q=q,length=length,zeta=zeta,X=float(X),
        chi_height_mode=float(abs(response.sol(X)[0]/slope)),
        chi_height_uniform=float(abs(uniform.sol(X)[0]/slope)),
        bvp_residuals=[float(np.max(k.rms_residuals)) for k in (base,response,pressure,uniform)])
