"""Recompute the three numerical campaigns from the archive root.

Use an allocated compute node for a complete campaign. This program overwrites
the deposited outputs, so run it in an extracted working copy of the archive.
"""
from pathlib import Path
import json,os
from run_revision import run
from wetting_transport import campaign as wetting
from thermocapillary_benchmark import campaign as thermocapillary

if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    R=Path(__file__).resolve().parent.parent
    os.chdir(R)
    (R/'outputs').mkdir(exist_ok=True)
    run(R/'outputs')
    (R/'outputs/wetting_transport_controlled.json').write_text(json.dumps(wetting(),indent=2))
    (R/'outputs/thermocapillary_final.json').write_text(json.dumps(thermocapillary(),indent=2))
    print('All three numerical campaigns completed')
    