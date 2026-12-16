"""Regenerate the reported baseline numbers from deposited fresh outputs."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent.parent
d=json.loads((R/'outputs/revision_results.json').read_text())
f=json.loads((R/'outputs/figure_metadata.json').read_text())
values=dict(ResponseCoefficient=f"{d['coefficient']['Mh']:.7f}",DragCoefficient=f"{d['coefficient']['Mdrag']:.7f}",CoarseError=f"{100*abs(d['mesh'][0]['relative_error']):.3f}",FineError=f"{100*abs(d['mesh'][-1]['relative_error']):.4f}",FieldError=f"{100*d['exact_flow'][-1]['relative_field_error']:.5f}",NoiseSlope=f"{f['kramers_slope']:.3f}")
(R/'source/numerical_values.tex').write_text('\n'.join(f"\\newcommand{{\\{k}}}{{{v}}}" for k,v in values.items())+'\n')
(R/'outputs/baseline_numerical_values.json').write_text(json.dumps(values,indent=2))
print(json.dumps(values,indent=2))
