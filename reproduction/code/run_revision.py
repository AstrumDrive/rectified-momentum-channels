"""Reproduce converged branches, independent response and falsifiable benchmarks."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from direct_solver import simulate, flow
from independent_response import coefficients
from equilibrium import branch, fixed_wall

def exact_flow(nx,ny):
    Lx,Ly,zeta=8.,16.,.2;dx=Lx/nx;dy=Ly/ny
    x=(np.arange(nx)+.5)*dx;y=np.arange(ny)*dy
    k=np.pi/Lx;q=2*np.pi/Ly
    fx=np.zeros((nx-1,ny));fy=np.cos(k*x[:,None])*np.cos(q*(y+dy/2)[None,:])
    g=dict(dx=dx,dy=dy,y=y,Ly=Ly)
    ux,uy,info=flow(fx,fy,g,zeta=zeta)
    exacty=k*k/(zeta*(k*k+q*q))*np.cos(k*x[:,None])*np.cos(q*(y+dy/2)[None,:])
    exactx=k*q/(zeta*(k*k+q*q))*np.sin(k*(np.arange(nx-1)+1)[:,None]*dx)*np.sin(q*y[None,:])
    err=np.sqrt((np.sum((uy-exacty)**2)+np.sum((ux-exactx)**2))/(np.sum(exacty**2)+np.sum(exactx**2)))
    mutant_y=np.full_like(uy,np.mean(uy))
    mutant_x=np.full_like(ux,np.mean(ux))
    mutant_error=np.sqrt((np.sum((mutant_y-exacty)**2)+np.sum((mutant_x-exactx)**2))/(np.sum(exacty**2)+np.sum(exactx**2)))
    return dict(nx=nx,ny=ny,relative_field_error=float(err),divergence_max=info['divergence_max'],zero_mode_mutant_error=float(mutant_error))

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();co=coefficients()
    result=dict(coefficient=co,mesh=[],phase=[],amplitude=[],drag=[],branches=[],exact_flow=[],controls={})
    def save():
        (out/'revision_results.json').write_text(json.dumps(result,indent=2)+'\n')
    for nx,ny in [(40,32),(60,48),(80,64),(120,96),(160,128)]:
        rr=simulate(nx,ny,eps=.001)
        rr['predicted']=.5*rr['eps']*(-.1)*co['q']*rr['theta']*co['Mh']
        rr['relative_error']=(rr['U']-rr['predicted'])/rr['predicted']
        result['mesh'].append(rr);result['exact_flow'].append(exact_flow(nx,ny));save()
        print('mesh',nx,ny,rr['relative_error'],flush=True)
    for ph in np.linspace(-np.pi,np.pi,9):
        rr=simulate(120,96,eps=.001,phase=float(ph))
        rr['predicted']=.5*rr['eps']*(-.1)*co['q']*rr['theta']*co['Mh']*np.sin(ph)
        result['phase'].append(rr);save()
    for eps in (.0005,.001,.002,.004,.008):
        rr=simulate(120,96,eps=eps)
        rr['predicted']=.5*eps*(-.1)*co['q']*rr['theta']*co['Mh']
        result['amplitude'].append(rr);save()
    for beta in (0.,.02,.05,.1,.2,.4):
        rr=simulate(120,96,eps=0.,drag_eps=beta)
        rr['predicted']=.5*beta*(-.1)*co['q']*rr['theta']*co['Mdrag']
        result['drag'].append(rr);save()
    for nx in (241,481,961,1921,3841):
        fold,rows=branch(nx)
        result['branches'].append(dict(nx=nx,fold=fold,rows=rows));save()
    v=simulate(60,48,eps=.001,theta=0.)
    eps0=simulate(60,48,eps=0.)
    target=result['mesh'][-1]
    result['controls']=dict(thermal_zero=v['U'],wall_zero=eps0['U'],
        sign_mutation_rejected=bool(abs(target['U']+target['predicted'])>abs(target['predicted'])*.01),
        factor_two_mutation_rejected=bool(abs(target['U']-2*target['predicted'])>abs(target['predicted'])*.01),
        nonconstant_flow_mutation_rejected=bool(result['exact_flow'][-1]['zero_mode_mutant_error']>.01))
    profile=fixed_wall(-.25)
    pert=profile['phi'].copy();pert[50]+=.001;dx=profile['x'][1]-profile['x'][0]
    bad=(pert[2:]-2*pert[1:-1]+pert[:-2])/dx**2-pert[1:-1]*(pert[1:-1]**2-1)
    result['controls']['profile_clean_residual']=profile['residual']
    result['controls']['profile_perturbed_residual']=float(max(abs(bad)))
    assert abs(v['U'])<1e-14 and abs(eps0['U'])<1e-14
    assert abs(target['relative_error'])<.002
    assert result['exact_flow'][-1]['relative_field_error']<.002
    assert all(r['equilibrium_residual']<1e-8 and r['divergence_max']<1e-9 and r['budget_relative_residual']<1e-9 for r in result['mesh']+result['phase']+result['amplitude']+result['drag'])
    assert result['controls']['profile_clean_residual']<1e-8<result['controls']['profile_perturbed_residual']
    assert all(result['controls'][k] for k in ('sign_mutation_rejected','factor_two_mutation_rejected','nonconstant_flow_mutation_rejected'))
    result['elapsed_seconds']=time.monotonic()-start
    result['source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    save();print(json.dumps({'output':str(out),'seconds':result['elapsed_seconds'],'coefficient':co,'finest':target,'controls':result['controls']},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',default='outputs');a=p.parse_args();run(a.out)
