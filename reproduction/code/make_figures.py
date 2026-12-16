"""Render revised figures from deposited data, retaining original figure filenames."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from critical_scaling import gain_k

def render(data_path,out):
    d=json.loads(Path(data_path).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'cm'})
    C=['#0072B2','#D55E00','#009E73','#CC79A7']
    def save(fig,name):
        fig.savefig(out/name,bbox_inches='tight');fig.savefig(out/(Path(name).stem+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.3),layout='constrained')
    ph=d['phase'];ax[0].plot([r['phase'] for r in ph],[1e6*r['U'] for r in ph],'o',color=C[0],label='2D equilibrium + flow')
    pp=np.linspace(-np.pi,np.pi,201);co=d['coefficient']
    ax[0].plot(pp,1e6*.5*.001*(-.1)*co['q']*.05*co['Mh']*np.sin(pp),'-',color=C[1],label='independent response')
    ax[0].set(xlabel=r'$\varphi$',ylabel=r'$U\times10^6$',title='(a) independent amplitude')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncol=2,frameon=False,fontsize=8)
    amp=d['amplitude'];ax[1].semilogx([r['eps'] for r in amp],[r['U']/r['predicted'] for r in amp],'o-',color=C[0])
    ax[1].axhline(1,color=C[1],ls='--');ax[1].set(xlabel=r'$\epsilon_h$',ylabel=r'$U/U_{\rm lin}$',title='(b) finite wall amplitude')
    ax[1].set_xticks([.001,.004],[r'$10^{-3}$',r'$4\times10^{-3}$']);ax[1].xaxis.set_minor_locator(NullLocator())
    dr=d['drag'];ax[2].plot([r['drag_eps'] for r in dr],[1e6*r['U'] for r in dr],'o',color=C[0])
    ax[2].plot([r['drag_eps'] for r in dr],[1e6*r['predicted'] for r in dr],'-',color=C[1])
    ax[2].set(xlabel=r'$\beta$',ylabel=r'$U\times10^6$',title='(c) modulated friction')
    save(fig,'fig3_driftlaw.pdf')

    fig,ax=plt.subplots(2,2,figsize=(7.2,5.0),layout='constrained')
    fine=d['branches'][-1];r=fine['rows'];fold=fine['fold']
    ax[0,0].semilogy([-v['h'] for v in r],[v['chi'] for v in r],color=C[0],label='stationary branch')
    ax[0,0].axvline(-fold['h'],ls=':',color='0.4',label='fold')
    ax[0,0].set(xlabel=r'$-h_0$',ylabel=r'$|dX_{\rm eq}/dh_0|$',title='(a) bound branch, before the fold');ax[0,0].legend(frameon=False)
    av=np.logspace(-2.3,-.3,60);gamma=2*np.sqrt(2)/3;q=2*np.pi/64
    fixed=q*av/(av**2+2*gamma*q*q);opt=np.full_like(av,1/(2*np.sqrt(2*gamma)))
    periodic=np.max([n*q*av/(av**2+2*gamma*(n*q)**2) for n in range(1,17)],axis=0)
    ax[0,1].loglog(av,opt,color=C[2],label='continuous optimum')
    ax[0,1].loglog(av,periodic,':',color='k',label='periodic optimum')
    ax[0,1].loglog(av,fixed,'--',color=C[1],label=r'fixed $q=q_0$')
    ax[0,1].set(xlabel=r'$a$',ylabel=r'$G/D_0$',title='(b) short-range linear coefficient');ax[0,1].legend(frameon=False,fontsize=7)
    ts=np.logspace(np.log10(.005),np.log10(.1),12);ks=np.array([abs(gain_k(t)[0]) for t in ts])
    scale=np.exp(np.mean(np.log(ks)-.89*np.log(ts)))
    ax[1,0].loglog(ts,ks,'o',color=C[0],label='boundary response');ax[1,0].loglog(ts,scale*ts**.89,color=C[3],label=r'$t^{0.89}$')
    ax[1,0].set(xlabel=r'$t=|T-T_c|/T_c$',ylabel=r'$|K|$',title='(c) bulk-critical suppression');ax[1,0].legend(frameon=False)
    ell=np.linspace(2,14,60);sr=.1*q*np.exp(-ell)/(gamma*q*q+np.exp(-ell));lr=.1*q*2/ell**3/(gamma*q*q+6/ell**4)
    ax[1,1].semilogy(ell,lr/sr,color=C[1]);ax[1,1].axhline(1,color='0.6',ls=':')
    ax[1,1].set(xlabel=r'$\ell/\xi$',ylabel=r'$G_{\rm vdW}/G_{\rm SR}$',title='(d) coupling range')
    save(fig,'fig2_ranking.pdf')

    fig,ax=plt.subplots(1,2,figsize=(7.2,2.5),layout='constrained')
    m=d['mesh'];ex=d['exact_flow']
    ax[0].loglog([8/r['nx'] for r in m],[abs(r['relative_error']) for r in m],'o-',color=C[0],label='drift amplitude')
    ax[0].loglog([8/r['nx'] for r in ex],[r['relative_field_error'] for r in ex],'s-',color=C[1],label='exact Darcy field')
    ax[0].set(xlabel=r'$\Delta x$',ylabel='relative error',title='(a) independent amplitude and field');ax[0].legend(frameon=False)
    for r,col in zip(d['branches'][::2],(C[3],C[1],C[0])):
        ax[1].semilogy([-v['h'] for v in r['rows']],[v['chi'] for v in r['rows']],color=col,label=f"{r['nx']} nodes")
    ax[1].set(xlabel=r'$-h_0$',ylabel=r'$|dX_{\rm eq}/dh_0|$',title='(b) stationary branch refinement');ax[1].legend(frameon=False)
    save(fig,'validation.pdf')

    # Unchanged chiral and noise models, with explicit data and parameters.
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.4),layout='constrained')
    z=np.linspace(-4,3,12000);dz=z[1]-z[0];pot=-z**3/3+z
    noise=np.linspace(.03,.08,9);taus=[]
    for dn in noise:
        inner=np.cumsum(np.exp(-pot/dn))*dz;mask=(z>=-1)&(z<=2.5)
        taus.append(np.sum(np.exp(pot[mask]/dn)*inner[mask])*dz/dn)
    slope=np.polyfit(1/noise,np.log(taus),1)
    ax[0].plot(1/noise,np.log(taus),'o',color=C[0]);ax[0].plot(1/noise,np.polyval(slope,1/noise),color=C[3],label=f'slope {slope[0]:.3f}')
    ax[0].set(xlabel=r'$1/D_n$',ylabel=r'$\ln\tau$',title='(a) activated escape');ax[0].legend(frameon=False)
    N=400;L=2*np.pi;x=np.arange(N)*L/N;X,Y=np.meshgrid(x,x,indexing='ij')
    V=lambda xx:np.sin(xx)+.2*np.sin(2*xx)
    def mean(F,dn):
        J=np.sum(np.exp((V(X)-V(X-Y)-F*Y)/dn))*(L/N)**2
        return L*dn*(1-np.exp(-L*F/dn))/J
    ns=np.geomspace(.05,2,12);vn=[abs(.5*(mean(.4,dn)+mean(-.4,dn))) for dn in ns]
    ax[1].semilogx(ns,1e3*np.array(vn),'o-',color=C[0]);ax[1].set(xlabel=r'$D_n$',ylabel=r'$|v_{\rm net}|\times10^3$',title='(b) noise-enabled transport')
    ds=np.geomspace(.001,1,200);ax[2].loglog(ds,1/(2*np.sqrt(ds)),color=C[0])
    for temp,col in [(.02,C[1]),(.002,C[2])]:
        cutoff=(3*8*temp/4)**(2/3);ax[2].axvline(cutoff,ls='--',color=col,label=rf'$k_BT={temp}$')
    ax[2].set(xlabel=r'$\Delta$',ylabel=r'$\chi$',title='(c) thermal operating cutoff');ax[2].legend(frameon=False,fontsize=7)
    save(fig,'fig4_noise.pdf')
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.6),layout='constrained')
    def chiral(q1,q2,p1,p2):
        y=np.arange(128)*2*np.pi/128;Y,Z=np.meshgrid(y,y,indexing='ij')
        phase=lambda a:a[0]*Y+a[1]*Z
        field=np.sin(phase(q1)+p1)+np.sin(phase(q2)+p2)
        temp=np.sin(phase((q1[0]+q2[0],q1[1]+q2[1])))
        ky=2*np.pi*np.fft.fftfreq(128,d=2*np.pi/128);KY,KZ=np.meshgrid(ky,ky,indexing='ij')
        dy=lambda a:np.fft.ifft2(1j*KY*np.fft.fft2(a)).real
        dz=lambda a:np.fft.ifft2(1j*KZ*np.fft.fft2(a)).real
        prod=dy(field)*dy(temp)+dz(field)*dz(temp)
        return float(np.mean(-dy(field)*prod)),float(np.mean(-dz(field)*prod))
    cases=[((1,1),(1,-1)),((1,1),(2,-1)),((1,2),(3,-2))]
    vals=[chiral(a,b,.6,.9) for a,b in cases];loc=np.arange(3)
    ax[0].bar(loc-.18,[r[0] for r in vals],.36,color=C[0],label=r'$\langle u_y\rangle$')
    ax[0].bar(loc+.18,[r[1] for r in vals],.36,color=C[1],label=r'$\langle u_z\rangle$')
    ax[0].set_xticks(loc,['balanced','chiral 1','chiral 2']);ax[0].axhline(0,color='0.5',lw=.6)
    ax[0].set(ylabel='mean velocity',title='(a) prescribed chiral patterns')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncol=2,frameon=False)
    ps=np.linspace(-np.pi,np.pi,17);vv=[chiral((1,1),(2,-1),p/2,p/2)[1] for p in ps]
    ax[1].plot(ps,vv,'o',color=C[1]);ax[1].plot(ps,vv[8]*np.cos(ps),color=C[3])
    ax[1].set(xlabel=r'$\varphi_1+\varphi_2$',ylabel=r'$\langle u_z\rangle$',title='(b) even phase law')
    save(fig,'fig5_transverse.pdf')
    (Path(data_path).parent/'figure_metadata.json').write_text(json.dumps(dict(kramers_slope=float(slope[0]),spinodal_fold=fold,chiral_values=vals,parameters=dict(A=1,kappa=1,xi=1,c=.5,zeta=.2,gamma_T=-.1,Lx=8,Ly=16,h0=-.75)),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='outputs/revision_results.json');p.add_argument('--out',default='source/figs');a=p.parse_args();render(a.data,a.out)
