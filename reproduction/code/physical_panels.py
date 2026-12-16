"""Reproduce the film fields and explanatory diagrams. Run with Python from any directory."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from direct_solver import equilibrium, forces, flow

root=Path(__file__).resolve().parents[1]/'outputs'
out=root.parent/'source/figs'
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.titlepad':6,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix',
                     'axes.labelpad':2,'axes.linewidth':.65,'xtick.major.size':3,'ytick.major.size':3})
blue,red,ink,teal='#1367a2','#bd4b0b','#192f44','#00776e'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),dpi=650,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def fields():
    phi,g=equilibrium(nx=120,ny=96,h0=-.75,eps=.001,phase=np.pi/2)
    fx,fy=forces(phi,g,theta=.05,gamma_T=-.1)
    ux,uy,d=flow(fx,fy,g,zeta=.2)
    x,y=g['x'],g['y']
    yf=y+g['dy']/2
    rho=(1+phi)/2
    rf=(rho+np.roll(rho,-1,axis=1))/2
    U=(rf*uy).sum()/rho.sum()
    J=(rf*uy).sum(axis=0)/rho.sum(axis=0).mean()
    pair=(J[:48]+J[48:])/2
    assert abs(pair.mean()-U)<1e-16 and abs(U-6.237377241909819e-7)<1e-14
    assert d['divergence_max']<1e-10 and g['residual']<1e-9
    assert np.all(np.diff(phi,axis=0)>0) and np.all(phi[0]<0)
    X=np.array([np.interp(0,row,x) for row in phi.T])
    T=.05*np.sin(np.pi*y/8)
    print('U, paired mean, X range, extrema of paired J, divergence:',U,pair.mean(),X.min(),X.max(),pair.min(),pair.max(),d['divergence_max'])
    np.savez_compressed(root/'fields.npz',x=x,y=y,y_face=yf,phi=phi,X=X,T=T,ux=ux,uy=uy,J=J,paired=pair,U=U)
    fig,axs=plt.subplots(2,2,figsize=(7.15,4.25),layout='constrained')
    a,b,c,e=axs.ravel()
    for ax in (a,b,c,e):
        ax.set_xlabel(r'$y$')
        ax.set_xlim(0,16)
        ax.set_xticks([0,4,8,12,16])
    for ax,v,col in [(a,X,blue),(b,T,red)]:
        ax.grid(alpha=.2)
        ax.plot(np.r_[y,16],np.r_[v,v[0]],color=col,lw=1.55)
    a.set(title='(a) Equilibrium interface',ylabel=r'$X(y)$ at $\phi=0$')
    a.ticklabel_format(useOffset=False)
    b.set(title='(b) Imposed temperature',ylabel=r'$T(y)$')
    b.axhline(0,color=ink,lw=.55)
    v=(uy+np.roll(uy,1,axis=1))/2
    w=np.pad(ux,((1,1),(0,0)))
    w=(w[1:]+w[:-1])/2
    # The horizontal direction in the plot is y. Interpolate staggered velocities to cell centres.
    cyc=lambda f: np.column_stack([f,f[:,0]])
    yy=np.r_[y,16]
    vm=1e3*np.abs(v).max()
    im=c.pcolormesh(yy,x,cyc(v)*1e3,shading='nearest',rasterized=True,cmap='RdBu_r',vmin=-vm,vmax=vm)
    c.streamplot(yy,x,cyc(v),cyc(w),color=ink,density=(.75,.52),linewidth=.54,arrowsize=.68)
    c.set(title='(c) Darcy flow',ylabel=r'$x$',ylim=(0,8),yticks=[0,2,4,6,8])
    cb=fig.colorbar(im,ax=c,pad=.02,aspect=19)
    cb.set_label(r'$10^3 u_y$')
    e.set(title='(d) Residual after pairing',xlim=(0,8),xticks=[0,2,4,6,8],ylabel=r'$10^6 J_{\rm pair}(y)$')
    e.axhline(0,lw=.55,color=ink)
    e.plot(yf[:48],pair*1e6,color=teal,lw=1.5)
    e.axhline(U*1e6,color=red,ls='--',lw=1.1,label=r'$10^6 U$')
    e.legend(frameon=False,loc='lower center')
    save(fig,'film_fields')

def arrow(ax,start,end,col):
    ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',lw=1.4,color=col,shrinkA=0,shrinkB=0))
def sketch(ax):
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
def slab(ax,y,color):
    ax.add_patch(Rectangle((.03,.04),.94,y-.04,color=color,lw=0))
def support(ax):
    ax.add_patch(Rectangle((.03,.015),.94,.065,fc='#cfd5db',ec=ink,lw=.6,hatch='///'))
def label(ax,x,y,s,col=ink):
    ax.text(x,y,s,color=col,ha='center',va='center')

def geometry():
    fig,axs=plt.subplots(1,3,figsize=(7.12,1.88),layout='constrained')
    a,b,c=axs
    for ax in axs: sketch(ax)
    a.set_title('(a) Darcy drag')
    slab(a,.94,'#e4f2f7')
    for xx in np.linspace(.12,.88,6):
        for yy in [.19,.77]:
            a.add_patch(Circle((xx,yy),.037,fc='#96aaba',ec=ink,lw=.6))
    label(a,.5,.9,'Stationary matrix')
    arrow(a,(.25,.59),(.75,.59),blue)
    label(a,.5,.67,r'Flow $\mathbf{u}$',blue)
    arrow(a,(.75,.39),(.25,.39),red)
    label(a,.5,.30,r'Drag $-\zeta\mathbf{u}$',red)
    support(a)
    for ax,title,level in [(b,'(b) Bound film',.32),(c,'(c) Continuous wetting',.69)]:
        ax.set_title(title)
        slab(ax,.94,'#faf0df')
        slab(ax,level,'#cee6f4')
        support(ax)
        ax.plot([.03,.97],[level]*2,color=blue,lw=1.5)
        ax.annotate('',xy=(.15,level),xytext=(.15,.08),arrowprops=dict(arrowstyle='<->',lw=.85,color=ink,shrinkA=0,shrinkB=0))
        label(ax,.22,(level+.08)/2,r'$\ell$')
        label(ax,.61,(level+.08)/2,'Liquid',blue)
        label(ax,.56,(.94+level)/2,'Vapor',red)
    c.plot([.03,.97],[.32]*2,ls=':',color=blue,lw=.85)
    arrow(c,(.85,.35),(.85,.65),teal)
    save(fig,'drag_wetting')

def transverse():
    y=np.arange(128)*2*np.pi/128
    Y,Z=np.meshgrid(y,y)
    fig=plt.figure(figsize=(7.16,2.05))
    a=fig.add_axes([.005,.015,.32,.91],projection='3d')
    a.set_title('(a) Modulated interface',y=.98,pad=0)
    a.set_box_aspect((1,1,.5),zoom=.86)
    a.view_init(31,-55)
    a.set(xlabel=r'$y$',ylabel=r'$z$',zlabel=r'$X$',xticks=[],yticks=[],zticks=[])
    a.xaxis.labelpad=a.yaxis.labelpad=a.zaxis.labelpad=-13
    for i,k in enumerate([1,-1]):
        arg1=Y+k*Z+.6
        arg2=2*Y-k*Z+.9
        h=np.sin(arg1)+np.sin(arg2)
        vz=-np.mean(k*(np.cos(arg1)-np.cos(arg2))*(np.cos(arg1)+2*np.cos(arg2))*3*np.cos(3*Y))
        assert abs(vz+.75*k*np.cos(1.5))<1e-12
        print('c, transverse response:',k,vz)
        if i==0:
            a.plot_surface(Y,Z,h,cmap='RdBu_r',rstride=2,cstride=2,linewidth=0,antialiased=False,rasterized=True,shade=False)
        ax=fig.add_axes([.355+.333*i,.185,.193,.675])
        ax.set_title(['(b) Plan view','(c) Reflected pattern'][i])
        ax.pcolormesh(np.r_[y,2*np.pi],np.r_[y,2*np.pi],np.pad(h,((0,1),(0,1)),mode='wrap'),
                      shading='gouraud',vmin=-2,vmax=2,cmap='RdBu_r',rasterized=True)
        ax.set(xticks=[0,np.pi,2*np.pi],yticks=[0,np.pi,2*np.pi],xticklabels=['0',r'$\pi$',r'$2\pi$'],yticklabels=['0',r'$\pi$',r'$2\pi$'],xlabel=r'$y$',ylabel=r'$z$')
        ax.tick_params(pad=1)
        ax.annotate('',xy=(1.16,.5-.32*k),xytext=(1.16,.5+.32*k),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',lw=1.7,color=teal))
        ax.text(1.22,.5,r'$\langle u_z\rangle$',transform=ax.transAxes,ha='left',va='center',color=teal,rotation=90)
    save(fig,'transverse_geometry')

if __name__=='__main__':
    fields()
    geometry()
    transverse()

