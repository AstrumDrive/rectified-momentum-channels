"""Assess all reported amplitudes and demonstrate meaningful failure controls."""
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'
t=json.loads((OUT/'thermocapillary_final.json').read_text())
w=json.loads((OUT/'wetting_transport_controlled.json').read_text())
b=json.loads((OUT/'revision_results.json').read_text())
for name,digest in b['source_hashes'].items():
    assert hashlib.sha256((ROOT/'code'/name).read_bytes()).hexdigest()==digest,name
assert len(t)==15
assert len(w['direct_comparisons'])==45
assert len(w['continuum_approach'])==112
assert len(w['amplitude_controls'])==3
for name,digest in w['source_hashes'].items():
    assert hashlib.sha256((ROOT/'code'/name).read_bytes()).hexdigest()==digest, name
for r in t:
    assert max(r['DtN_residuals'])<1e-8
    assert r['reciprocity_residual']<1e-10
    assert abs(r['analytic_overlap']-r['exact_speed'])<1e-10
fine=[r for r in t if r['N']==5120]
def accepted(U,reference):
    return abs(U-reference)<=max(1e-10,.001*abs(reference))
controls=[]
for r in fine:
    assert accepted(r['U'],r['exact_speed'])
    if abs(r['exact_speed'])>1e-6:
        status=dict(S=r['S'],sign_rejected=not accepted(-r['U'],r['exact_speed']),
                    factor_two_rejected=not accepted(2*r['U'],r['exact_speed']),
                    homogenized_response_rejected=not accepted(r['mean_only_overlap'],r['exact_speed']))
        assert all(status[k] for k in status if k!='S')
        controls.append(status)
for r in w['direct_comparisons']:
    assert r['equilibrium_residual']<2e-9
    assert r['divergence_max']<1e-8
    assert r['budget_relative_residual']<1e-8
    assert max(r['coefficient_residuals'])<2e-9
wfine=[r for r in w['direct_comparisons'] if r['nx']==160]
assert max(abs(r['relative_error']) for r in wfine)<.003
assert all(abs(r['U']-2*r['predicted'])>.1*abs(r['predicted']) for r in wfine)
assert max(abs(r['relative_normalized_change']) for r in w['amplitude_controls'])<1e-5
assert b['controls']['sign_mutation_rejected'] and b['controls']['factor_two_mutation_rejected']
assert b['controls']['nonconstant_flow_mutation_rejected']
assert b['exact_flow'][-1]['zero_mode_mutant_error']>.99
summary=dict(thermocapillary_finest=fine,thermocapillary_negative_controls=controls,
             wall_response_max_finest_relative_error=max(abs(r['relative_error']) for r in wfine),
             wall_amplitude_halving_max_relative_change=max(abs(r['relative_normalized_change']) for r in w['amplitude_controls']),
             scope='Height susceptibility and liquid-weighted velocity are assessed as distinct observables; no device calibration or nonlinear stability claim.',
             source_hashes_verified=w['source_hashes'])
gains={}
for Ly in (8.,16.,32.):
    rows=[r for r in wfine if r['Ly']==Ly]
    gains[str(Ly)]=dict(coefficient_ratio=abs(rows[-1]['Mh']/rows[0]['Mh']),
                       U_ratio=rows[-1]['U']/rows[0]['U'])
summary['wall_affinity_comparison']=gains
(OUT/'scientific_verification.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='thermocapillary_finest'},indent=2))
