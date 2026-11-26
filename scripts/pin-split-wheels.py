"""Use the PyTorch wheel URLs from the locked source, not a second general index."""
import platform
import re
import sys
import tomllib
from pathlib import Path

lock, requirements = map(Path, sys.argv[1:])
text = requirements.read_text()
arch = platform.machine()
for p in tomllib.loads(lock.read_text())['package']:
    if p['name'] not in ('torch', 'torchvision'):
        continue
    assert p['source']['registry'] == 'https://download.pytorch.org/whl/cu132'
    wheels = [w for w in p['wheels'] if w['url'].endswith(f'_{arch}.whl') and '-cp312-cp312-manylinux_' in w['url']]
    assert len(wheels) == 1, (p['name'], wheels)
    w = wheels[0]
    pat = rf'^{p["name"]}==[^\n]+(?:\n    --hash=[^\n]+)*'
    text, n = re.subn(pat, lambda m: f'{p["name"]} @ {w["url"]} --hash={w["hash"]}', text, flags=re.M)
    assert n == 1, p['name']
requirements.write_text(text)
