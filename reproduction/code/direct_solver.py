"""Nonlinear equilibrium and conservative staggered finite-volume Darcy flow.

The force includes the full tangential projector. The coefficient in Eq17 is
never supplied to this solver. Variable positive drag is allowed.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

def equilibrium(nx=80,ny=64,h0=-.75,eps=.001,phase=np.pi/2,Lx=8.,Ly=16.,c=.5,tol=1e-9):
    dx=Lx/nx; dy=Ly/ny; x=(np.arange(nx)+.5)*dx; y=np.arange(ny)*dy
    ax=(2-c*dx)/(2+c*dx); bh=2*dx/(2+c*dx)
    diagonals=np.full(nx,-2.);diagonals[0]+=ax;diagonals[-1]=-3.
    lapx=sparse.diags([np.ones(nx-1),diagonals,np.ones(nx-1)],[-1,0,1],format='csr')/dx**2
    lapy=sparse.diags([np.ones(ny-1),-2*np.ones(ny),np.ones(ny-1)],[-1,0,1],format='lil')
    lapy[0,-1]=1;lapy[-1,0]=1;lapy=lapy.tocsr()/dy**2
    lap=sparse.kron(lapx,sparse.eye(ny))+sparse.kron(sparse.eye(nx),lapy)
    h=h0+eps*np.sin(2*np.pi/Ly*y+phase)
    b=np.zeros((nx,ny));b[0]=bh*h/dx**2;b[-1]=2/dx**2
    ss=(-c+np.sqrt(c*c+2*np.sqrt(2)*(h0+1/np.sqrt(2))))/np.sqrt(2)
    X=-np.sqrt(2)*np.arctanh(ss)
    phi=np.tile(np.tanh((x-X)/np.sqrt(2))[:,None],(1,ny)).ravel()
    b=b.ravel()
    def residual(v):return lap@v+b-v*(v*v-1)
    for it in range(30):
        rr=residual(phi);err=np.max(abs(rr))
        if err<tol:break
        J=lap-sparse.diags(3*phi*phi-1)
        step=spsolve(J.tocsc(),-rr);alpha=1.
        while alpha>1/1024 and np.max(abs(residual(phi+alpha*step)))>=err:alpha/=2
        phi+=alpha*step
    else:raise RuntimeError('2D nonlinear equilibrium did not converge')
    return phi.reshape(nx,ny),dict(x=x,y=y,dx=dx,dy=dy,h=h,residual=float(err),iterations=it,Lx=Lx,Ly=Ly,c=c)

def forces(phi,grid,theta=.05,gamma_T=-.1,project=True):
    nx,ny=phi.shape;dx,dy=grid['dx'],grid['dy'];q=2*np.pi/grid['Ly'];c=grid['c']
    ghost=((2-c*dx)*phi[0]+2*grid['h']*dx)/(2+c*dx)
    right=2-phi[-1]
    padded=np.vstack([ghost,phi,right])
    px=(padded[2:]-padded[:-2])/(2*dx)
    py=(np.roll(phi,-1,axis=1)-np.roll(phi,1,axis=1))/(2*dy)
    xface_px=(phi[1:]-phi[:-1])/dx
    xface_py=(py[1:]+py[:-1])/2
    yface_px=(px+np.roll(px,-1,axis=1))/2
    yface_py=(np.roll(phi,-1,axis=1)-phi)/dy
    C=3/(2*np.sqrt(2))
    Ty=q*theta*np.cos(q*grid['y'])
    Tyface=q*theta*np.cos(q*(grid['y']+dy/2))
    fx=-gamma_T*C*Ty[None,:]*xface_px*xface_py if project else np.zeros_like(xface_px)
    fy=gamma_T*C*Tyface[None,:]*(yface_px*yface_px+(0 if project else yface_py*yface_py))
    return fx,fy

def flow(fx,fy,grid,zeta=.2,drag_eps=0.,drag_phase=np.pi/2):
    nx,ny=fy.shape;dx,dy=grid['dx'],grid['dy'];q=2*np.pi/grid['Ly'];y=grid['y']
    if abs(drag_eps)>=1:raise ValueError('Drag must remain positive')
    mx=np.broadcast_to(1/(zeta*(1+drag_eps*np.sin(q*y+drag_phase))),(nx-1,ny)).copy()
    my=np.broadcast_to(1/(zeta*(1+drag_eps*np.sin(q*(y+dy/2)+drag_phase))),(nx,ny)).copy()
    rhs=np.zeros((nx,ny))
    rhs[:-1]+=mx*fx/dx;rhs[1:]-=mx*fx/dx
    fluxy=my*fy;rhs+=(fluxy-np.roll(fluxy,1,axis=1))/dy
    # A=-div(m grad), assembled directly from face incidences.
    ids=np.arange(nx*ny).reshape(nx,ny)
    left=np.r_[ids[:-1].ravel(),ids.ravel()]
    right=np.r_[ids[1:].ravel(),np.roll(ids,-1,axis=1).ravel()]
    conduct=np.r_[(mx/dx**2).ravel(),(my/dy**2).ravel()]
    row=np.r_[left,right,left,right];col=np.r_[left,right,right,left]
    val=np.r_[conduct,conduct,-conduct,-conduct]
    mat=sparse.coo_matrix((val,(row,col)),shape=(nx*ny,nx*ny)).tocsr()
    pressure=np.zeros(nx*ny);pressure[1:]=spsolve(mat[1:,1:].tocsc(),-rhs.ravel()[1:])
    pressure=pressure.reshape(nx,ny)
    ux=mx*(fx-(pressure[1:]-pressure[:-1])/dx)
    uy=my*(fy-(np.roll(pressure,-1,axis=1)-pressure)/dy)
    div=np.zeros((nx,ny));div[:-1]+=ux/dx;div[1:]-=ux/dx
    div+=(uy-np.roll(uy,1,axis=1))/dy
    pin=float(np.sum(fx*ux)+np.sum(fy*uy))
    diss=float(np.sum(ux*ux/mx)+np.sum(uy*uy/my))
    budget=abs(pin-diss)/(abs(pin)+1e-300)
    return ux,uy,dict(divergence_max=float(np.max(abs(div))),pressure=pressure,budget_relative_residual=budget)

def simulate(nx=80,ny=64,eps=.001,theta=.05,phase=np.pi/2,h0=-.75,drag_eps=0.,drag_phase=np.pi/2,project=True,
             Lx=8.,Ly=16.,c=.5,zeta=.2):
    phi,g=equilibrium(nx,ny,h0,eps,phase,Lx=Lx,Ly=Ly,c=c)
    fx,fy=forces(phi,g,theta,project=project)
    ux,uy,diagnostics=flow(fx,fy,g,zeta=zeta,drag_eps=drag_eps,drag_phase=drag_phase)
    rho=(1+phi)/2;rho_y=(rho+np.roll(rho,-1,axis=1))/2
    U=float(np.sum(rho_y*uy)/np.sum(rho))
    return dict(U=U,nx=nx,ny=ny,eps=eps,theta=theta,phase=phase,h0=h0,drag_eps=drag_eps,Lx=Lx,Ly=Ly,q=2*np.pi/Ly,c=c,zeta=zeta,
        equilibrium_residual=g['residual'],divergence_max=diagnostics['divergence_max'],budget_relative_residual=diagnostics['budget_relative_residual'])
