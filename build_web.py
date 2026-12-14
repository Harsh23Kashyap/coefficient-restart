"""Source-bound display projection, with explicit 12-significant-digit floats."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'web'
OUT.mkdir(exist_ok=True)
STEPS=[0,1,5,20,60,120]
METHODS=['mu','epsilon_mu','one_pg_mu','pg']

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float):return float(format(x,'.12g'))
    return x

def main():
    with np.load(ROOT/'analysis/study.npz') as archive:
        d={key:archive[key] for key in archive.files}
    inp=json.loads((ROOT/'data/inputs.json').read_text())
    for si,seed in enumerate([11,29,47]):
        for qi,q in enumerate([0,3,15]):
            cases=[]
            for j,row in enumerate(inp['test']):
                cases.append(dict(id=f'S{seed}-Q{q}-T{j:03d}',test_index=j,source_row=row['source_row_0_based'],label=row['label'],pixels=row['pixels'],norm=float(d['norm'][j]),reference_h=d['reference_h'][si,:,j].tolist(),reference_sse=float(d['reference_loss'][si,j]),quantized_h=d['quantized'][si,qi,:,j].tolist(),arms={m:dict(loss=d['loss'][si,qi,mi,:,j].tolist(),h=[d['trace'][si,qi,mi,t,:,j].tolist() for t in STEPS]) for mi,m in enumerate(METHODS)}))
            payload=clean(dict(seed=seed,quantization_levels=q,dictionary=d['dictionary'][si].tolist(),steps=STEPS,methods=METHODS,cases=cases,display_precision='12 significant digits; full float64 arrays in repository analysis/study.npz',data_attribution='Alpaydin and Kaynak, UCI Optical Recognition of Handwritten Digits, 1998, CC BY4.0, DOI10.24432/C50P49'))
            (OUT/f'seed-{seed}-q-{q}.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
    overview=dict(summary=json.loads((ROOT/'analysis/summary.json').read_text()),steps=STEPS,methods=METHODS)
    (OUT/'overview.json').write_text(json.dumps(overview,separators=(',',':'))+'\n')
    # All projected numerical states and curves must remain near original float64.
    maximum=0.
    for si,seed in enumerate([11,29,47]):
        for qi,q in enumerate([0,3,15]):
            p=json.loads((OUT/f'seed-{seed}-q-{q}.json').read_text())
            for j,row in enumerate(p['cases']):
                for mi,m in enumerate(METHODS):
                    a=np.array(row['arms'][m]['h']);b=d['trace'][si,qi,mi,STEPS,:,j]
                    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(row['arms'][m]['loss'],d['loss'][si,qi,mi,:,j],rtol=1e-10,atol=1e-10)
                    maximum=max(maximum,float(np.max(np.abs(a-b))))
    (ROOT/'analysis/web-projection-check.json').write_text(json.dumps(dict(passed=True,cases=1152,arms=4608,snapshots=27648,maximum_coefficient_difference=maximum,precision='12 significant digits'),indent=2)+'\n')
    print('All1152case projections checked')

if __name__=='__main__':main()
