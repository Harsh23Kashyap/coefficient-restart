"""Reproduce in isolation; preserve original arrays and display assets unchanged."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
for name,h in json.loads((root/'seal.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
with tempfile.TemporaryDirectory() as tmp:
    target=Path(tmp)
    (target/'analysis').mkdir()
    shutil.copytree(root/'data',target/'data')
    for name in ['study.py','check.py','build_web.py']:shutil.copy2(root/name,target/name)
    subprocess.run([sys.executable,'study.py'],cwd=target,check=True)
    subprocess.run([sys.executable,'check.py'],cwd=target,check=True)
    with np.load(root/'analysis/study.npz') as a,np.load(target/'analysis/study.npz') as b:
        diffs={}
        for name in a.files:
            np.testing.assert_allclose(a[name],b[name],rtol=1e-8,atol=1e-8)
            diffs[name]=float(np.max(np.abs(a[name]-b[name])))
    first=json.loads((root/'analysis/summary.json').read_text());fresh=json.loads((target/'analysis/summary.json').read_text())
    for key in ['cases','quantized_primary_cases','traces','candidate_wins','candidate_losses','candidate_ties']:assert first[key]==fresh[key],key
    assert abs(first['primary_mean_normalized_excess_decrease']-fresh['primary_mean_normalized_excess_decrease'])<1e-10
    subprocess.run([sys.executable,'build_web.py'],cwd=target,check=True)
    # Website hashes bind saved original display assets. Fresh projection is checked
    # against its own independently reproduced arrays, not substituted in the release.
for name,h in json.loads((root/'WEBSITE_RELEASE.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
for name in ['app.js','style.css']:
    version=hashlib.sha256((root/'web'/name).read_bytes()).hexdigest()[:12]
    assert f'{name}?v={version}' in (root/'web/index.html').read_text(),name
report=dict(passed=True,max_fresh_array_differences=diffs,rtol=1e-8,atol=1e-8,published_assets_unchanged=True)
(root/'PORTABILITY_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
