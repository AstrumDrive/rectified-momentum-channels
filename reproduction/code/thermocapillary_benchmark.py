"""Known hot/cold ridge pump: independent boundary solve versus analytic speed.

Reference: Crowdy, Mayer & Hodes, PR Fluids 8, 094201 (2023),
Eqs. 8-12, 55/72, and 58. Unit lateral period, viscosity and beta Delta T.
M = partial_y u = partial_x T at the lower menisci, consistently with
the dimensional Eq. 5 and Eq. 67. T=1 on the hot plate [-L,0], T=0
on the cold plate [S,S+L], both no-slip; menisci are insulating.
The half-space Fourier DtN maps are -|D| for heat and -2|D| for
tangential Stokes velocity with zero normal velocity. The analytic
speed is not supplied to either temperature or velocity solve.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator, cg
from numpy.polynomial.legendre import leggauss

def prime(z,rho,terms=80):
    z=np.asarray(z,dtype=complex)
    out=1-z
    for n in range(1,terms+1):
        t=rho**(2*n)
        out=out*(1-t*z)*(1-t/z)
    return out

def geometry(rho,r):
    alpha=1j*r
    R=prime(1/alpha.conjugate(),rho)*prime(alpha.conjugate(),rho)/(prime(1/alpha,rho)*prime(alpha,rho))
    def Z(z):
        z=complex(z)
        value=R*prime(z/alpha,rho)*prime(z*alpha,rho)/(prime(z/alpha.conjugate(),rho)*prime(z*alpha.conjugate(),rho))
        return -1j*np.log(value)/(2*np.pi)
    L=-float(Z(rho).real)
    S=float(Z(-1).real)%1
    return L,S

def annulus_parameters(L,S):
    # Positive, bounded variables: rho in (0,1), rho<r<1.
    def unpack(v):
        rho=1/(1+np.exp(-v[0]))
        z=1/(1+np.exp(-v[1]))
        return rho,rho+(1-rho)*z
    def residual(v):
        return np.asarray(geometry(*unpack(v)))-[L,S]
    sol=least_squares(residual,[-3.,-2.],bounds=([-16.,-16.],[8.,8.]),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=500)
    if not sol.success or np.max(abs(residual(sol.x)))>1e-10:
        raise RuntimeError(('geometry inversion',sol.message,residual(sol.x)))
    return unpack(sol.x)

def exact_speed(rho,r,terms=500):
    m=np.arange(1,terms+1)
    n=2*m-1
    values=(-1.)**(m+1)*(r**n-(rho/r)**n)/(n*n*(1+rho**n))
    return float(2/np.pi**2*np.sum(values))

def analytic_overlap(rho,r,nodes=160):
    """Independent prime-product quadrature of the published reciprocal formula."""
    alpha=1j*r
    t,w=leggauss(nodes);theta=np.pi*(t+1)/2
    def arc(radius):
        z=radius*np.exp(1j*theta)
        value=prime(z/alpha,rho)*prime(z*alpha.conjugate(),rho)/(prime(z/alpha.conjugate(),rho)*prime(z*alpha,rho))
        return float(np.pi/2*np.dot(w,np.log(abs(value))))
    return -(arc(1)-arc(rho))/(4*np.pi**2)

def boundary_solution(L=.1,S=.2,N=1280):
    x=(np.arange(N)+.5)/N
    hot=x>1-L
    cold=(x>S)&(x<S+L)
    gas=~(hot|cold)
    ix=np.flatnonzero(gas)
    k=2*np.pi*np.fft.fftfreq(N,d=1/N)
    def absD(v):
        return np.fft.ifft(abs(k)*np.fft.fft(v)).real
    def product(v):
        full=np.zeros(N);full[ix]=v
        return absD(full)[ix]
    operator=LinearOperator((len(ix),len(ix)),matvec=product,dtype=float)
    def solve(rhs):
        v,info=cg(operator,rhs,rtol=2e-11,atol=1e-12,maxiter=8*N)
        if info!=0:raise RuntimeError(('CG did not converge',N,info))
        rel=np.linalg.norm(product(v)-rhs)/max(np.linalg.norm(rhs),1e-30)
        if rel>1e-8:raise RuntimeError(('DtN residual',rel))
        full=np.zeros(N);full[ix]=v
        return full,rel
    T=hot.astype(float)
    heat,rT=solve(-absD(T)[ix]);T+=heat
    M=np.fft.ifft(1j*k*np.fft.fft(T)).real
    u,rU=solve(-M[ix]/2)
    aux,rA=solve(np.ones(len(ix))/2)
    U=float(np.mean(u))
    overlap=float(-np.mean(aux*M))
    # Preserves each meniscus' exact total temperature drop rather than
    # replacing a patterned response by another fitted coefficient.
    uniform_response=float(np.mean(aux[ix]))
    mean_only_overlap=float(-uniform_response*np.sum(M[ix])/N)
    return dict(L=L,S=S,N=N,U=U,overlap=overlap,mean_only_overlap=mean_only_overlap,
                net_marangoni_integral=float(np.sum(M[ix])/N),mean_aux_response=uniform_response,
                DtN_residuals=[rT,rU,rA],reciprocity_residual=abs(U-overlap),
                wall_temperature_error=float(max(np.max(abs(T[hot]-1)),np.max(abs(T[cold])))),
                insulating_heat_residual=float(np.max(abs(absD(T)[ix]))))

def campaign():
    rows=[]
    for S in (.15,.4,.65):
        rho,r=annulus_parameters(.1,S)
        exact=exact_speed(rho,r)
        for N in (320,640,1280,2560,5120):
            row=boundary_solution(.1,S,N)
            row.update(rho=float(rho),r=float(r),exact_speed=exact,analytic_overlap=analytic_overlap(rho,r),absolute_error=abs(row['U']-exact),
                       relative_error=(row['U']-exact)/exact if abs(exact)>1e-12 else None)
            print('THERMOCAPILLARY',json.dumps(row),flush=True)
            rows.append(row)
    return rows

if __name__=='__main__':
    from pathlib import Path
    rows=campaign()
    Path('thermocapillary_results.json').write_text(json.dumps(rows,indent=2))
