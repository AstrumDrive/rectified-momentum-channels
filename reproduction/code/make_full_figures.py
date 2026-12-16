"""Scientific figures from the deposited physical comparison and wetting data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
from thermocapillary_benchmark import annulus_parameters,exact_speed

ROOT=Path(__file__).resolve().parent.parent
O=ROOT/'outputs';F=ROOT/'source/figs'
T=json.loads((O/'thermocapillary_final.json').read_text())
W=json.loads((O/'wetting_transport_controlled.json').read_text())
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'cm'})
C=['#0072B2','#D55E00','#009E73','#CC79A7']
def save(fig,name):
    # Replace only after both formats have been generated successfully.
    for ext in ('pdf','png'):
        tmp=F/(name+'.tmp.'+ext)
        fig.savefig(tmp,dpi=180,bbox_inches='tight')
        tmp.replace(F/(name+'.'+ext))
    plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(7.2,2.65),layout='constrained')
ss=np.linspace(.1,.7,31)
yy=[exact_speed(*annulus_parameters(.1,s)) for s in ss]
ax[0].plot(ss,yy,color=C[1],label='published analytic solution')
fine=[r for r in T if r['N']==5120]
ax[0].plot([r['S'] for r in fine],[r['U'] for r in fine],'o',color=C[0],label='Laplace + Stokes solution')
ax[0].axhline(0,color='.6',lw=.7)
ax[0].set(xlabel=r'$S$',ylabel=r'$U_\infty$',title='(a) hot/cold ridge pump')
ax[0].legend(frameon=False,loc='upper left',fontsize=7)
r=[r for r in T if r['S']==.15]
ax[1].loglog([1/v['N'] for v in r],[abs(v['relative_error']) for v in r],'o-',color=C[0])
ax[1].set(xlabel=r'$\Delta x$',ylabel='relative speed error',title='(b) spatial refinement')
ax[1].set_xticks([1/5120,1/1280,1/320],[r'$1/5120$',r'$1/1280$',r'$1/320$'])
ax[1].xaxis.set_minor_locator(NullLocator())
save(fig,'thermocapillary')

fig,ax=plt.subplots(1,3,figsize=(7.2,2.65),layout='constrained')
fine=W['continuum_approach']
for Ly,col in zip((8.,16.,32.),C):
    d=sorted([r for r in fine if r['Ly']==Ly],key=lambda x:x['distance_to_halfspace_fold'])
    x=[r['distance_to_halfspace_fold'] for r in d]
    ax[0].loglog(x,[r['chi_height_mode'] for r in d],color=col,label=rf'$L_y={Ly:g}$')
    ax[1].semilogx(x,[-.1*r['q']*r['Mh']/2 for r in d],color=col)
    r=sorted([r for r in W['direct_comparisons'] if r['Ly']==Ly and r['nx']==160],key=lambda x:x['h0'])
    dh=[v['h0']+9*np.sqrt(2)/16 for v in r]
    ax[1].plot(dh,[v['response_per_wall_thermal_amplitude'] for v in r],'o',ms=3,color=col)
    ax[2].semilogx(dh,[1e8*v['U'] for v in r],'o-',ms=3,color=col)
ax[0].loglog(x,[r['chi_height_uniform'] for r in d],'--',color='.25',label=r'$q=0$')
ax[0].set(ylabel='height response per wall affinity',title='(a) uniform and patterned modes')
ax[1].set(ylabel=r'$U/(\epsilon_h\Theta)$',title='(b) transport coefficient')
ax[2].set(ylabel=r'$U\times10^8$',title='(c) controlled wall amplitude')
for a in ax:
    a.set_xlabel(r'$h_0-h_{\rm sp}$')
    a.invert_xaxis()
ax[2].set_xticks([.002,.01,.05],[r'$2\times10^{-3}$',r'$10^{-2}$',r'$5\times10^{-2}$'])
ax[2].xaxis.set_minor_locator(NullLocator())
fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
save(fig,'wetting_transport')

summary=json.loads((O/'scientific_verification.json').read_text())
fin=next(r for r in T if r['N']==5120 and r['S']==.15)
values={
 'BenchmarkExactSpeed':f"{fin['exact_speed']:.8f}",
 'BenchmarkMeasuredSpeed':f"{fin['U']:.8f}",
 'BenchmarkRelativeError':f"{100*abs(fin['relative_error']):.4f}",
 'WettingMaxError':f"{100*summary['wall_response_max_finest_relative_error']:.3f}",
 'AmplitudeHalvingChange':f"{summary['wall_amplitude_halving_max_relative_change']:.2g}",
 'WettingGainShort':f"{summary['wall_affinity_comparison']['8.0']['coefficient_ratio']:.2f}",
 'WettingGainMiddle':f"{summary['wall_affinity_comparison']['16.0']['coefficient_ratio']:.2f}",
 'WettingGainLong':f"{summary['wall_affinity_comparison']['32.0']['coefficient_ratio']:.2f}",
}
(ROOT/'source/full_values.tex').write_text('\n'.join(f"\\newcommand{{\\{k}}}{{{v}}}" for k,v in values.items())+'\n')
(O/'full_numerical_values.json').write_text(json.dumps(values,indent=2))
print(json.dumps(values,indent=2))
