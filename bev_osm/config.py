"""One configuration interface for the four methods and three datasets."""
from copy import deepcopy
from pathlib import Path
import os
import yaml

METHODS = ('mia', 'diffmap', 'ldpoly', 'star')
DATASETS = ('kitti', 'boreas', 'nuscenes')
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'assets': {'mia_repo': 'third_party/MapItAnywhere',
               'mia_checkpoint': 'weights/mapper-excl-ood.ckpt',
               'ldpoly_repo': 'third_party/LDPoly',
               'kl_checkpoint': 'weights/kl-f8/model.ckpt',
               'map_machine_repo': 'third_party/map-machine',
               'kl_sha256': 'c9890a9697c53045ad52965b33aadc3429d43a644c9af4c01ede3d551f3adf0a'},
    'vision': {'policy': 'official'},
    'model': {},
    'train': {'epochs': 50, 'batch_size': 1, 'lr': 1e-4, 'weight_decay': .01,
              'workers': 0, 'seed': 42, 'clip_grad': 5., 'threads': 4},
}


def merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(method, dataset, override=None):
    if method not in METHODS or dataset not in DATASETS:
        raise ValueError('Use a registered method and dataset')
    config = deepcopy(DEFAULTS)
    for path in [ROOT/'configs/methods'/f'{method}.yaml',
                 ROOT/'configs/datasets'/f'{dataset}.yaml']:
        if not path.is_file():
            raise FileNotFoundError(f'Missing shipped configuration: {path}; use an editable install of the repository')
        merge(config, yaml.safe_load(path.read_text()) or {})
    if override:
        merge(config, yaml.safe_load(Path(override).read_text()) or {})
    config['method'], config['dataset'] = method, dataset
    if method == 'star' and config['vision']['policy'] != 'frozen':
        raise ValueError('The two-stage star method requires frozen visual features and fixed TRAIN statistics')
    for key, value in config['assets'].items():
        if not key.endswith('sha256'):
            config['assets'][key] = str(Path(os.path.expandvars(value)).expanduser().resolve())
    return config
