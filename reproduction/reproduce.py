"""Rebuild results in an empty directory, or check archived numerical data."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys
import numpy as np

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True,help='New directory; existing directories are refused')
p.add_argument('--from-data',action='store_true',help='Use archived campaigns instead of recomputing')
args=p.parse_args()
if not __debug__:raise RuntimeError("Use Python with assertions enabled")
work=args.output.resolve()
work.mkdir(parents=True,exist_ok=False)
shutil.copytree(base/'code',work/'code')
(work/'source/figs').mkdir(parents=True)
if args.from_data:
    (work/'outputs').mkdir()
    for f in ('revision_results','thermocapillary_final','wetting_transport_controlled'):
        shutil.copy2(base/'outputs'/f'{f}.json',work/'outputs')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
def run(name):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-B','code/'+name+'.py'],cwd=work,check=True)
if not args.from_data:run('reproduce_numerics')
for name in ('verify_full','film_checks','make_figures','extract_reported_values',
             'make_full_figures','make_setup','physical_panels','verify_fold',
             'verify_response_identity','verify_thermocapillary_identity',
             'verify_discrete_mode','verify_wetting_limits'):
    run(name)
for name in ('baseline_numerical_values.json','full_numerical_values.json'):
    assert json.loads((base/'outputs'/name).read_text())==json.loads((work/'outputs'/name).read_text()),name
for name in ('numerical_values.tex','full_values.tex'):
    assert (base/'source'/name).read_text().strip()==(work/'source'/name).read_text().strip(),name
def figures(path):return sorted(x.name for x in (path/'source/figs').glob('*.pdf') if x.stat().st_size>0)
assert len(figures(work))==11 and figures(work)==figures(base)
with np.load(work/'outputs/fields.npz') as generated, np.load(base/'outputs/fields.npz') as reference:
    assert set(generated.files)==set(reference.files)
    for key in generated.files:
        np.testing.assert_allclose(generated[key],reference[key],atol=1e-11,rtol=1e-8,err_msg=key)
r=json.loads((work/'outputs/film_checks.json').read_text())
print('Two-layer speeds (m/s):',r['pentane_speed_m_per_s'])
print('Wall values:',[x['wall_value'] for x in r['profiles']])
print('Reported numbers and film arrays agree. All eleven figure files generated.')
