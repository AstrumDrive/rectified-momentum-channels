"""Connect stationary wall response and transport in the same Darcy model."""
import json
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from independent_response import coefficients
from direct_solver import simulate

HSP=-9*np.sqrt(2)/16

def one_mode(Ly):
    rows=[]
    q=2*np.pi/Ly
    for h in (-.72,-.75,-.78,-.79,-.794):
        eps=min(2e-4,.01*(h-HSP))
        coeff=coefficients(h0=h,q=q)
        s=(-.5+np.sqrt(.25+2*np.sqrt(2)*(h+1/np.sqrt(2))))/np.sqrt(2)
        chi0=abs(-np.sqrt(2)/((1-s*s)*(.5+np.sqrt(2)*s)))
        for nx,ny in ((80,64),(120,96),(160,128)):
            data=simulate(nx=nx,ny=ny,h0=h,eps=eps,Ly=Ly)
            predicted=.5*eps*(-.1)*q*.05*coeff['Mh']
            data.update(predicted=predicted,Mh=coeff['Mh'],chi_uniform_halfspace=chi0,
                        response_per_wall_thermal_amplitude=data['U']/(eps*.05),
                        relative_error=(data['U']-predicted)/predicted,
                        coefficient_residuals=coeff['bvp_residuals'])
            if data['equilibrium_residual']>2e-9:raise RuntimeError(('equilibrium',data))
            if data['divergence_max']>1e-8:raise RuntimeError(('divergence',data))
            print('WETTING',json.dumps(data),flush=True)
            rows.append(data)
    return rows

def campaign():
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups=list(pool.map(one_mode,(8.,16.,32.)))
    rows=[r for group in groups for r in group]
    Path('wetting_direct_checkpoint.json').write_text(json.dumps(rows,indent=2))
    amplitude_controls=[]
    for Ly in (8.,16.,32.):
        ref=next(r for r in rows if r['Ly']==Ly and r['h0']==-.794 and r['nx']==160)
        half=simulate(nx=160,ny=128,h0=-.794,eps=ref['eps']/2,Ly=Ly)
        half['relative_normalized_change']=half['U']/(ref['U']/2)-1
        amplitude_controls.append(half)
    # Same Lx=8 transport normalization as in the nonlinear comparison.
    fine=[]
    for Ly in (8.,16.,32.,64.):
        for dh in np.geomspace(1e-6,.04,28):
            h=HSP+dh
            co=coefficients(h0=h,q=2*np.pi/Ly,length=8.)
            fine.append(dict(distance_to_halfspace_fold=float(dh),Ly=Ly,**co))
    hashes={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
            for f in ('direct_solver.py','independent_response.py','wetting_transport.py')}
    return dict(direct_comparisons=rows,amplitude_controls=amplitude_controls,continuum_approach=fine,source_hashes=hashes,
                scope='quasistatic prescribed-temperature Darcy model, controlled small wall amplitude; no fluctuating apparatus')

if __name__=='__main__':
    data=campaign()
    Path('wetting_transport_results.json').write_text(json.dumps(data,indent=2))
    print('WETTING_COMPLETE',len(data['direct_comparisons']),len(data['continuum_approach']),flush=True)
