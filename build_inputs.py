"""Deterministic row-hash sampling; no model outcomes consulted."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
out={'training':[],'test':[]}
for split,name,count in [('training','optdigits.tra',512),('test','optdigits.tes',128)]:
    lines=(ROOT/'sources'/name).read_text().splitlines()
    expected=3823 if split=='training' else 1797
    assert len(lines)==expected
    rows=[]
    for i,line in enumerate(lines):
        vals=[int(x) for x in line.split(',')]
        assert len(vals)==65 and all(0<=v<=16 for v in vals[:64]) and 0<=vals[64]<=9
        key=hashlib.sha256(f'nmf-restart-2026-12-14:{split}:{i}:{line}'.encode()).hexdigest()
        rows.append((key,i,vals))
    for key,i,vals in sorted(rows)[:count]:
        out[split].append({'source_row_0_based':i,'selection_hash':key,'pixels':vals[:64],'label':vals[64]})
(ROOT/'data/inputs.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:len(v) for k,v in out.items()})
