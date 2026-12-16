"""Draw the model geometry and prescribed patterns, not simulation data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'mathtext.fontset':'cm'})
fig,(ax,pat)=plt.subplots(1,2,figsize=(7.2,2.55),gridspec_kw={'width_ratios':[1.65,1]},layout='constrained')
y=np.linspace(0,1,500);X=1.28-.13*np.sin(2*np.pi*y+.9)
ax.fill_between(y,0,X,color='#f1ece4')
ax.fill_between(y,X,3,color='#e0f1fb')
ax.fill_between(y,X-.08,X+.08,color='#78b7d9',alpha=.65)
ax.plot(y,X,color='#0072b2',lw=1.4)
ax.add_patch(Rectangle((0,-.16),1,.16,facecolor='#bdbdbd',edgecolor='0.3',hatch='///',lw=.6))
ax.plot([0,1],[3,3],color='0.4',lw=.8)
ax.text(.5,2.62,r'liquid, $\phi=+1$',ha='center')
ax.text(.5,.49,r'vapor, $\phi=-1$',ha='center')
ax.annotate(r'diffuse interface, $\phi=0$',xy=(.86,float(np.interp(.86,y,X))),xytext=(.98,2.06),ha='right',arrowprops={'arrowstyle':'->','lw':.7})
ax.text(.5,-.49,r'rigid wall, affinity $h(y)$',ha='center')
# gamma_T < 0: the gradient is positive near y=0 and negative near y=Ly/2.
for ya,yb in [(.23,.06),(.45,.62)]:
    ax.annotate('',xy=(yb,1.68),xytext=(ya,1.68),arrowprops={'arrowstyle':'->','color':'#d55e00','lw':1.6})
ax.text(.02,1.99,'alternating traction',color='#a74c00',fontsize=8)
ax.set(xlim=(-.04,1.04),ylim=(-.76,3.18),xticks=[0,1],xticklabels=['0',r'$L_y$'],yticks=[0,3],yticklabels=['0',r'$L_x$'],xlabel=r'$y$ (periodic)',ylabel=r'$x$ (wall normal)',title='(a) wall-bound phase layer')
ax.spines[['right','top','bottom']].set_visible(False)
ax.tick_params(length=2)
pat.plot(y,np.sin(2*np.pi*y),label=r'$T/\Theta$',color='#d55e00')
pat.plot(y,np.sin(2*np.pi*y+.9),label=r'$(h-h_0)/\epsilon_h$',color='#0072b2',ls='--')
pat.axhline(0,color='0.7',lw=.6)
pat.set(xlim=(0,1),ylim=(-1.12,1.12),xticks=[0,.5,1],xticklabels=['0',r'$L_y/2$',r'$L_y$'],yticks=[-1,0,1],xlabel=r'$y$',ylabel='normalized pattern',title='(b) adjustable relative phase')
pat.spines[['right','top']].set_visible(False)
pat.legend(loc='upper center',bbox_to_anchor=(.5,-.26),ncol=1,frameon=False,fontsize=8)
target=R/'source/figs/setup.pdf'
temporary=target.with_name('setup.tmp.pdf')
fig.savefig(temporary,bbox_inches='tight');temporary.replace(target)
fig.savefig(target.with_suffix('.png'),dpi=200,bbox_inches='tight')
plt.close(fig)
(R/'outputs/setup_metadata.json').write_text(json.dumps({'kind':'schematic','not_equilibrium_data':True,'phase_for_illustration':.9,'liquid_phi':1,'vapor_phi':-1,'periodic_coordinate':'y','wall_normal':'x'},indent=2)+'\n',encoding='utf-8')
print(target)
