"""Fetch pinned author sources and published weights, never reduced substitutes."""
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile
from .manifest import sha256, save_json

SOURCES = {
    'mia_repo': ('https://github.com/MapItAnywhere/MapItAnywhere.git',
                 '6dbfaa569c7f384204a9c4c5b915414c1c87451f'),
    'ldpoly_repo': ('https://github.com/HeinzJiao/LDPoly.git',
                    '6f9d3419755704c12ee7de0f2c024cb083dd23f7'),
    'map_machine_repo': ('https://github.com/tonyzzzzzz/map-machine.git',
                         '2f072bba7acd6f75d7a51107fd82ba9f85cba3fc'),
}
MIA_URL = 'https://huggingface.co/mapitanywhere/mapper/resolve/main/weights/mapper-excl-ood/model.ckpt'
MIA_SHA = '51a063fa03c24984bcf4bbd15d64011d83f72af209727bc6a5c3caee5aea2735'
KL_URL = 'https://ommer-lab.com/files/latent-diffusion/kl-f8.zip'
KL_SHA = 'c9890a9697c53045ad52965b33aadc3429d43a644c9af4c01ede3d551f3adf0a'


def fetch_source(path, url, commit):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', url, str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', commit], check=True)
    head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if head != commit:
        raise ValueError(f'{path} is at {head}; expected {commit}. Choose a fresh dependency directory.')
    dirty = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if dirty:
        raise ValueError(f'Author source has local tracked edits: {path}; preserve it and use a fresh checkout')
    return {'url': url, 'commit': commit, 'path': str(path.resolve())}


def download(url, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    request = urllib.request.Request(url, headers={'User-Agent': 'osm-generation-setup/1.0'})
    with urllib.request.urlopen(request, timeout=120) as source, partial.open('wb') as target:
        shutil.copyfileobj(source, target, length=1024*1024)
    partial.replace(path)


def setup(config, method='all'):
    assets = config['assets']; report = {'sources': {}, 'weights': {}}
    names = ['mia_repo', 'map_machine_repo']
    if method in ('all', 'diffmap', 'ldpoly'):
        names.append('ldpoly_repo')
    for name in names:
        report['sources'][name] = fetch_source(assets[name], *SOURCES[name])
    checkpoint = Path(assets['mia_checkpoint'])
    if not checkpoint.is_file():
        download(MIA_URL, checkpoint)
    if sha256(checkpoint) != MIA_SHA:
        raise ValueError('Published MIA checkpoint hash mismatch')
    report['weights']['mia'] = {'url': MIA_URL, 'path': str(checkpoint), 'sha256': MIA_SHA}
    if method in ('all', 'ldpoly'):
        checkpoint = Path(assets['kl_checkpoint'])
        if not checkpoint.is_file():
            archive = checkpoint.parent/'kl-f8.zip'
            if not archive.is_file():
                download(KL_URL, archive)
            with zipfile.ZipFile(archive) as source:
                names = [name for name in source.namelist() if Path(name).name == 'model.ckpt']
                if len(names) != 1:
                    raise ValueError('Expected exactly one KL-f8 model.ckpt in the official ZIP')
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                temporary = checkpoint.with_suffix('.partial')
                with source.open(names[0]) as src, temporary.open('wb') as dest:
                    shutil.copyfileobj(src, dest, length=1024*1024)
                if sha256(temporary) != KL_SHA:
                    raise ValueError('Published KL-f8 checkpoint hash mismatch')
                temporary.replace(checkpoint)
        if sha256(checkpoint) != KL_SHA:
            raise ValueError('KL-f8 checkpoint hash mismatch; no partial parameter loading')
        report['weights']['kl_f8'] = {'url': KL_URL, 'path': str(checkpoint), 'sha256': KL_SHA}
    save_json(Path(assets['mia_checkpoint']).parent/'setup.json', report)
    return report
