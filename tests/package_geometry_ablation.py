"""Empaqueta fuente congelada, configuración y guía sin venv ni resultados."""
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def package():
    dest=ROOT/'dist/geometria_20261103.zip'
    if dest.exists(): raise FileExistsError(dest)
    files=list((ROOT/'src').rglob('*.py'))+[
        ROOT/'requirements-vm.txt',ROOT/'tests/__init__.py',
        *(ROOT/'tests'/n for n in ['run_geometry_ablation.py','analyze_geometry_ablation.py',
            'test_geometry_ablation.py','run_geometry_ablation_vm.sh','package_geometry_ablation.py']),
        ROOT/'config/geometria_20261103/B50.json',ROOT.parent/'docs-local/GUIA_GEOMETRIA_20261103.md']
    entries={p.relative_to(ROOT.parent).as_posix():p.read_bytes() for p in files}
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in entries.items()}
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in sorted(entries.items()): z.writestr(n,b)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
    dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n',encoding='ascii')
    print(dest,len(entries),'entradas verificadas')

if __name__=='__main__': package()
