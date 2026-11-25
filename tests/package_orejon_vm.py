"""Empaqueta sólo código, entradas, pruebas y guía; excluye entornos y resultados."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]


def build(name='orejon_vm_20261101'):
    if not name.replace('_','').replace('-','').isalnum():
        raise ValueError('Nombre de paquete inválido.')
    output=ROOT/'dist'/f'{name}.zip'
    if output.exists(): raise FileExistsError('Conservar paquete existente; preparar una versión nueva.')
    selected=set((ROOT/'src').rglob('*.py'))|set((ROOT/'tests').glob('*.py'))|set((ROOT/'config').rglob('*.json'))
    selected.update((ROOT/'data/e2k').glob('*.e2k'))
    selected.update((ROOT/'data/seeds').rglob('*.json'))
    selected.update((ROOT/'data/referencias/orejon').glob('*.json'))
    selected.update((ROOT/'data/referencias/orejon').glob('*.csv'))
    selected.update([ROOT/'requirements.txt',ROOT/'requirements-vm.txt'])
    entries={path.relative_to(ROOT).as_posix():path for path in selected}
    guide=ROOT.parent/'docs-local/OREJON_VM.md'
    if not guide.exists(): guide=ROOT/'docs-local/OREJON_VM.md'
    entries['docs-local/OREJON_VM.md']=guide
    manifest={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sorted(entries.items())}
    output.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(output,'x',compression=ZIP_DEFLATED) as archive:
        for entry,path in sorted(entries.items()): archive.write(path,name+'/'+entry)
        archive.writestr(name+'/BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2))
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(digest+'  '+output.name+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(package=str(output),files=len(entries),bytes=output.stat().st_size,sha256=digest),indent=2))
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='orejon_vm_20261101')
    build(parser.parse_args().name)
