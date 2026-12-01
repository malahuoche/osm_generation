"""Portable raw-image/OSM manifest. Geographic GT metadata never enters batches."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ('road', 'crossing', 'sidewalk', 'building', 'terrain', 'parking')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_records(manifest):
    path = Path(manifest).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty manifest')
    seen, groups = set(), {}
    for row in rows:
        if row['id'] in seen:
            raise ValueError(f'Duplicate sample ID: {row["id"]}')
        seen.add(row['id'])
        split = row['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid split: {split}')
        checked_groups = [row['scene_id']]
        if row.get('strict_region_holdout', False):
            checked_groups.append('region:' + row.get('region', row['scene_id']))
        for group in checked_groups:
            old = groups.setdefault((row['dataset'], group), split)
            if old != split:
                raise ValueError(f'Scene/region leakage across splits: {group}')
        row = dict(row)
        row['views'] = [dict(view) for view in row['views']]
        for view in row['views']:
            view['image'] = str((path.parent / view['image']).resolve())
        for key in ('target', 'stars', 'stars_file'):
            if isinstance(row.get(key), str):
                row[key] = str((path.parent / row[key]).resolve())
        yield row


class PreparedDataset(Dataset):
    def __init__(self, manifest, split, labels=True):
        self.manifest = Path(manifest).resolve()
        self.rows = [row for row in read_records(manifest) if row['split'] == split]
        if not self.rows:
            raise ValueError(f'No {split} samples in {manifest}')
        self.labels = labels
        self.grid = self.rows[0]['grid']
        self.dataset = self.rows[0]['dataset']
        if any(row['grid'] != self.grid or row['dataset'] != self.dataset for row in self.rows):
            raise ValueError('A loader must use one dataset and metric grid')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Whitelist visual inputs: do not forward gt_metadata, world poses,
        # location, timestamps used for GT alignment, or target paths to model.
        views = [{k: v[k] for k in ('image', 'camera', 'roll_pitch_degrees', 'T_ego_camera', 'channel')
                  if k in v} for v in row['views']]
        item = {'id': row['id'], 'views': views, 'grid': row['grid']}
        if not self.labels:
            return item
        with np.load(row['target'], allow_pickle=False) as archive:
            arrays = {k: archive[k].copy() for k in archive.files}
        h, w = self.grid['height'], self.grid['width']
        target = arrays.pop('target')
        if target.shape != (6, h, w) or not np.isin(target, [0, 1]).all():
            raise ValueError(f'Invalid native six-layer target: {row["id"]}')
        support = arrays.pop('support', np.ones((1, h, w), np.float32))
        valid = arrays.pop('target_valid', np.ones_like(support))
        if support.shape != (1, h, w) or valid.shape != support.shape:
            raise ValueError('Support and target_valid must use 1xHxW')
        if not np.isin(support, [0, 1]).all() or not np.isin(valid, [0, 1]).all():
            raise ValueError('Support masks must be binary')
        item.update(target=torch.from_numpy(target.astype(np.float32)),
                    support=torch.from_numpy((support * valid).astype(np.float32)),
                    extras={k: torch.from_numpy(v) for k, v in arrays.items()})
        stars = row.get('stars', row.get('stars_file', []))
        if isinstance(stars, str):
            stars = json.loads(Path(stars).read_text())
        item['stars'] = stars.get('stars', stars) if isinstance(stars, dict) else stars
        return item


def collate(samples):
    if any(x['grid'] != samples[0]['grid'] for x in samples):
        raise ValueError('Cannot mix metric grids in one batch')
    result = {'id': [x['id'] for x in samples], 'views': [x['views'] for x in samples],
              'grid': samples[0]['grid']}
    if 'target' in samples[0]:
        for key in ('target', 'support'):
            result[key] = torch.stack([x[key] for x in samples])
        keys = set(samples[0]['extras'])
        if any(set(x['extras']) != keys for x in samples):
            raise ValueError('Inconsistent structural supervision keys')
        result['extras'] = {k: torch.stack([x['extras'][k] for x in samples]) for k in keys}
        result['stars'] = [x['stars'] for x in samples]
    return result


def visual_inputs(batch):
    return {key: batch[key] for key in ('id', 'views', 'grid')}


def to_device(batch, device):
    result = dict(batch)
    for key in ('target', 'support'):
        if key in result:
            result[key] = result[key].to(device)
    if 'extras' in result:
        result['extras'] = {k: v.to(device) for k, v in result['extras'].items()}
    return result
