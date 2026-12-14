"""Bind HTML asset URLs to content hashes and write the runtime manifest."""
import hashlib
import json
import re
from pathlib import Path
root=Path(__file__).resolve().parent
p=root/'web/index.html'
s=p.read_text()
for name in ['app.js','style.css']:
    h=hashlib.sha256((root/'web'/name).read_bytes()).hexdigest()[:12]
    s=re.sub(re.escape(name)+r'(?:\?v=[a-f0-9]+)?',f'{name}?v={h}',s)
p.write_text(s)
(root/'WEBSITE_RELEASE.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'web').rglob('*')) if p.is_file()},indent=2)+'\n')
