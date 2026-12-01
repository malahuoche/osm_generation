"""Shared staged training and image-only evaluation; no experiment-path imports."""
from pathlib import Path
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .manifest import PreparedDataset, collate, visual_inputs, to_device, sha256, save_json


def split_protocol(manifest):
    path = Path(manifest).resolve().parent/'split-protocol.json'
    return json.loads(path.read_text()) if path.is_file() else {'provenance': 'legacy/custom manifest; no published protocol recorded'}


def validate_frontend_data(config, dataset):
    if config['vision'].get('surround') == 'hdmapnet_dino' and dataset.labels:
        if any(row.get('support_policy') != 'full_ego_roi' for row in dataset.rows):
            raise ValueError('HDMapNet-DINO requires full_ego_roi labels; rerun preprocess into a new output directory')


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; install a matching PyTorch CUDA wheel')
    return device


class Pipeline(nn.Module):
    def __init__(self, config, include_vision=True):
        super().__init__()
        self.config = config
        self.vision = None
        method = config['method']
        if method == 'star' and config['vision']['policy'] != 'frozen':
            raise ValueError('The two-stage star method requires frozen visual features')
        if method in ('mia', 'star'):
            self.ensure_vision()
            decoder = self.vision.take_decoder()
            if method == 'mia':
                from .methods.mia import MIAMethod
                self.method = MIAMethod(config, decoder=decoder)
            else:
                from .methods.star import StarMethod
                self.method = StarMethod(config, decoder=decoder)
        elif method == 'diffmap':
            from .methods.diffmap import DiffMapMethod
            self.method = DiffMapMethod(config)
        elif method == 'ldpoly':
            from .methods.ldpoly import LDPolyMethod
            self.method = LDPolyMethod(config)
        else:
            raise ValueError(f'Unknown method: {method}')
        if include_vision:
            self.ensure_vision()

    def ensure_vision(self):
        if self.vision is None:
            from .vision import MIAVision
            assets = self.config['assets']
            self.vision = MIAVision(assets['mia_repo'], assets['mia_checkpoint'],
                trainable=self.config['vision']['policy'], threads=self.config['train']['threads'],
                surround=self.config['vision'].get('surround', 'mia_warp'))
            if self.config['method'] in ('diffmap', 'ldpoly'):
                self.vision.discard_decoder()
        return self.vision

    def training_loss(self, batch, stage):
        if stage == 'codec':
            return self.method.loss(batch, None, stage)
        condition = self.vision(visual_inputs(batch))
        training_batch = dict(batch)
        training_batch['support'] = batch['support'] * condition['support']
        if not (training_batch['support'].sum((1,2,3)) > 0).all():
            raise ValueError('A training sample has empty visual/label support')
        if 'star_valid' in batch.get('extras', {}):
            training_batch['star_valid'] = batch['extras']['star_valid']
        return self.method.loss(training_batch, condition, stage)

    @torch.no_grad()
    def predict(self, batch, steps=None, generator=None):
        # Labels and geographic metadata cannot reach either prediction module.
        inputs = visual_inputs(batch)
        condition = self.vision(inputs)
        output = self.method.predict(inputs, condition, steps=steps, generator=generator)
        output['support'] = condition['support']
        for key, value in output.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite prediction: {key}')
        return output


def atomic_checkpoint(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary); temporary.replace(path)


def checkpoint_state(pipeline, config, stage, epoch, step, completed, manifest, optimizer=None,
                     batch_in_epoch=0, scheduler=None):
    return {'format_version': 2, 'origin': 'local staged training', 'config': config, 'method': pipeline.method.state_dict(),
            'vision': pipeline.vision.state_dict() if pipeline.vision is not None else None,
            'stage': stage, 'epoch': epoch, 'step': step, 'batch_in_epoch': batch_in_epoch,
            'completed_stages': list(completed),
            'manifest_sha256': sha256(manifest),
            'optimizer': optimizer.state_dict() if optimizer is not None else None,
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(),
                    'python': random.getstate(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    'mps': torch.mps.get_rng_state() if next(pipeline.parameters()).device.type == 'mps' else None}}


def restore(pipeline, checkpoint):
    pipeline.method.load_state_dict(checkpoint['method'], strict=True)
    if checkpoint['vision'] is not None:
        pipeline.ensure_vision().load_state_dict(checkpoint['vision'], strict=True)


@torch.no_grad()
def fit_feature_stats(pipeline, dataset, device):
    if not getattr(pipeline.method, 'requires_feature_stats', False) or pipeline.method.stats_ready:
        return
    pipeline.vision.eval()
    total = torch.zeros(128, dtype=torch.float64)
    squares = torch.zeros_like(total); count = 0.
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate)
    for batch in loader:
        condition = pipeline.vision(visual_inputs(batch))
        features = condition['bev'].cpu().double()
        mask = condition['support'].cpu().double()
        total += (features * mask).sum((0, 2, 3))
        squares += (features.square() * mask).sum((0, 2, 3))
        count += float(mask.sum())
    if count == 0:
        raise ValueError('No supported TRAIN feature pixels')
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(.01).sqrt()
    pipeline.method.set_feature_stats(mean.float(), std.float())


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy']); random.setstate(state['python'])
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    if torch.backends.mps.is_available() and state.get('mps') is not None:
        torch.mps.set_rng_state(state['mps'])


def make_optimizer(parameters, cfg, epochs):
    learning_rate = float(cfg['lr'])
    if cfg.get('scale_lr', False):
        learning_rate *= int(cfg['batch_size'])
    kind = cfg.get('optimizer', 'adamw').lower()
    if kind not in ('adam', 'adamw'):
        raise ValueError('optimizer must be adam or adamw')
    cls = torch.optim.Adam if kind == 'adam' else torch.optim.AdamW
    optimizer = cls(parameters, lr=learning_rate, weight_decay=float(cfg.get('weight_decay', 0.)))
    spec = cfg.get('scheduler', {'type': 'none'})
    typ = spec['type']
    interval = 'epoch'
    if typ == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=float(spec.get('eta_min', 1e-7)))
    elif typ == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(spec['gamma']))
    elif typ == 'multistep':
        milestones = sorted(set(max(1, int(epochs*f)) for f in spec['fractions']))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=float(spec['gamma']))
    elif typ == 'warmup':
        interval = 'step'
        length, start = int(spec['steps']), float(spec.get('start_factor', 1e-6))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: start+(1-start)*min(step/max(length,1),1.))
    elif typ == 'none':
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    else:
        raise ValueError(f'Unknown scheduler: {typ}')
    return optimizer, scheduler, interval


def train(config, manifest, out, device='auto', stage='all', resume=False,
          initial=None, max_steps=None):
    if max_steps is not None and max_steps < 1:
        raise ValueError('max_steps must be positive')
    for settings in [config['train'], *[dict(config['train'], **v) for v in config['train'].get('stages', {}).values()]]:
        if any(int(settings[k]) < 1 for k in ('epochs', 'batch_size', 'threads')) or int(settings['workers']) < 0:
            raise ValueError('epochs, batch_size, threads must be positive; workers nonnegative')
        if float(settings['lr']) <= 0:
            raise ValueError('lr must be positive')
    device = choose_device(device)
    torch.set_num_threads(config['train']['threads'])
    seed = int(config['train']['seed']); seed_everything(seed)
    dataset = PreparedDataset(manifest, 'train')
    validate_frontend_data(config, dataset)
    if dataset.dataset != config['dataset']:
        raise ValueError('Dataset flag disagrees with manifest')
    config['grid'] = dataset.grid
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError('Use a new output directory or --resume')
    if resume and initial:
        raise ValueError('--resume and --init are mutually exclusive')
    out.mkdir(parents=True, exist_ok=True)
    ck_path = out/'last.pt' if resume else Path(initial) if initial else None
    ck = torch.load(ck_path, map_location='cpu', weights_only=False) if ck_path else None
    if ck and (ck['config']['method'] != config['method'] or ck['config']['grid'] != dataset.grid):
        raise ValueError('Checkpoint method/grid differ from requested experiment')
    if resume and ck['manifest_sha256'] != sha256(manifest):
        raise ValueError('Resume requires the unchanged training manifest')
    if resume and ck['config'] != config:
        raise ValueError('Resume requires identical saved configuration')
    pipeline = Pipeline(config, include_vision=(config['method'] in ('mia', 'star')))
    if ck:
        restore(pipeline, ck)
    completed = list(ck.get('completed_stages', [])) if ck else []
    stages = list(pipeline.method.stages) if stage == 'all' else [stage]
    if any(s not in pipeline.method.stages for s in stages):
        raise ValueError(f'Valid stages: {pipeline.method.stages}')
    if initial and all(s in completed for s in stages):
        raise ValueError('--init already completed every requested stage; select the next stage or resume its original run')
    seed_everything(seed)
    if resume and ck:
        restore_rng(ck['rng'])
    save_json(out/'config.json', config)
    save_json(out/'provenance.json', {'manifest': str(Path(manifest).resolve()),
        'manifest_sha256': sha256(manifest), 'train_samples': len(dataset),
        'split_protocol': split_protocol(manifest),
        'train_ids': [r['id'] for r in dataset.rows], 'grid': dataset.grid,
        'checkpoint_selection': 'fixed final epoch; validation never selects test results',
        'methods': list(pipeline.method.stages), 'image_only_prediction': True})
    global_steps = 0; started = time.monotonic()
    for active in stages:
        if active in completed:
            continue
        required = list(pipeline.method.stages)[:list(pipeline.method.stages).index(active)]
        if any(s not in completed for s in required):
            raise RuntimeError(f'{active} requires completed stages {required}; use --stage all or --init')
        if active != 'codec':
            pipeline.ensure_vision()
        pipeline.to(device)
        pipeline.method.set_stage(active)
        if pipeline.vision is not None and hasattr(pipeline.vision, 'surround'):
            # Star's map stage must see the same frontend as its frozen structure model.
            pipeline.vision.surround.requires_grad_(config['method'] != 'star' or active == 'structure')
        if active != 'codec':
            fit_feature_stats(pipeline, dataset, device)
        train_cfg = dict(config['train'])
        train_cfg.update(config['train'].get('stages', {}).get(active, {}))
        epochs = int(train_cfg['epochs'])
        modules = pipeline.method if active == 'codec' else pipeline
        parameters = [p for p in modules.parameters() if p.requires_grad]
        optimizer, scheduler, scheduler_interval = make_optimizer(parameters, train_cfg, epochs)
        start_epoch, step, resume_batch = 0, 0, 0
        if resume and ck['stage'] == active and active not in completed:
            optimizer.load_state_dict(ck['optimizer'])
            start_epoch, step = ck['epoch'], ck['step']
            resume_batch = ck.get('batch_in_epoch', 0)
            scheduler.load_state_dict(ck['scheduler'])
            restore_rng(ck['rng'])
        for epoch in range(start_epoch, epochs):
            pipeline.train()
            permutation = torch.Generator().manual_seed(seed + epoch)
            loader = DataLoader(dataset, batch_size=int(train_cfg['batch_size']), shuffle=True,
                generator=permutation, num_workers=int(train_cfg['workers']), collate_fn=collate)
            losses = []
            for batch_number, raw in enumerate(loader):
                if epoch == start_epoch and batch_number < resume_batch:
                    continue
                batch = to_device(raw, device)
                terms = pipeline.training_loss(batch, active)
                loss = terms['loss']
                if not torch.isfinite(loss).all():
                    raise FloatingPointError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, float(train_cfg['clip_grad']))
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                if scheduler_interval == 'step':scheduler.step()
                if hasattr(pipeline.method, 'after_optimizer_step'):
                    pipeline.method.after_optimizer_step()
                step += 1; global_steps += 1
                losses.append(float(loss.detach()))
                save_json(out/'progress.json', {'stage': active, 'epoch': epoch+1, 'step': step,
                    'terms': {k: float(v.detach().mean()) if isinstance(v, torch.Tensor) else float(v)
                              for k, v in terms.items()}, 'elapsed_seconds': time.monotonic()-started})
                if max_steps is not None and global_steps >= max_steps:
                    # A smoke-budget interruption is not a completed model/stage.
                    atomic_checkpoint(out/'last.pt', checkpoint_state(pipeline, config, active,
                        epoch, step, completed, manifest, optimizer, batch_number + 1, scheduler))
                    save_json(out/'smoke.json', {'status': 'smoke_only', 'updates': global_steps,
                        'mean_loss': float(np.mean(losses)), 'not_a_trained_result': True})
                    return out/'last.pt'
            if scheduler_interval == 'epoch':scheduler.step()
            state = checkpoint_state(pipeline, config, active, epoch+1, step, completed, manifest, optimizer, scheduler=scheduler)
            atomic_checkpoint(out/'last.pt', state)
            print(f'{active} epoch {epoch+1}/{epochs} loss={np.mean(losses) if losses else float("nan"):.5f}', flush=True)
        completed.append(active)
        state = checkpoint_state(pipeline, config, active, epochs, step, completed, manifest, optimizer, scheduler=scheduler)
        atomic_checkpoint(out/f'{active}.pt', state); atomic_checkpoint(out/'last.pt', state)
        save_json(out/'status.json', {'completed_stages': completed, 'updates_last_stage': step})
    save_json(out/'complete.json', {'completed_stages': completed,
        'all_stages_complete': all(s in completed for s in pipeline.method.stages),
        'checkpoint_sha256': sha256(out/'last.pt'), 'manifest_sha256': sha256(manifest)})
    return out/'last.pt'


@torch.no_grad()
def evaluate(checkpoint, manifest, out, split='test', device='auto', steps=None,
             score=True, limit=None, assets_override=None, allow_incomplete=False):
    from .metrics import evaluate as score_maps
    from .report import write_prediction_report
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    if steps is not None and steps < 1:
        raise ValueError('steps must be positive')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = ck['config']
    if assets_override:
        config['assets'].update(assets_override)
    dataset = PreparedDataset(manifest, split, labels=score)
    validate_frontend_data(config, dataset)
    if dataset.grid != config['grid'] or dataset.dataset != config['dataset']:
        raise ValueError('Checkpoint grid/dataset mismatch')
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Preserve completed predictions; choose a new directory')
    device = choose_device(device); torch.set_num_threads(config['train']['threads'])
    pipeline = Pipeline(config)
    restore(pipeline, ck)
    if not allow_incomplete and not all(s in ck['completed_stages'] for s in pipeline.method.stages):
        raise RuntimeError('Incomplete training checkpoint; --allow-incomplete is for software diagnostics only')
    pipeline.method.set_stage(pipeline.method.stages[-1]); pipeline.to(device).eval()
    out.mkdir(parents=True, exist_ok=True); (out/'predictions').mkdir()
    records = []; totals = []
    # Per-ID seeds make outputs independent of ordering and evaluation subset.
    for i in range(min(len(dataset), limit) if limit is not None else len(dataset)):
        batch = to_device(collate([dataset[i]]), device)
        sid = batch['id'][0]
        seed = int.from_bytes(hashlib.sha256(f'{config["train"]["seed"]}:{sid}'.encode()).digest()[:8], 'little') % (2**31)
        seed_everything(seed)
        generator = torch.Generator(device=device).manual_seed(seed) if device.type != 'mps' else None
        prediction = pipeline.predict(batch, steps=steps, generator=generator)
        prob = prediction['prob'].cpu().numpy()
        support = prediction['support'].cpu().numpy()
        if prob.shape != (1, 6, dataset.grid['height'], dataset.grid['width']):
            raise ValueError('Invalid six-layer prediction shape')
        filename = f'{i:06d}.npz'
        np.savez_compressed(out/'predictions'/filename, prob=prob[0], support=support[0])
        record = {'id': sid, 'file': 'predictions/'+filename, 'seed': seed,
                  'source_index': i, 'image_only': True}
        if score:
            valid = support * batch['support'].cpu().numpy()
            target = batch['target'].cpu().numpy()
            record['metrics'] = score_maps(prob, target, valid, list(dataset.rows[0].get('classes',
                ['road','crossing','sidewalk','building','terrain','parking'])))
            # Sufficient statistics allow exact global IoU without loading all predictions.
            p = (prob >= .5) & (valid > 0); g = (target > 0) & (valid > 0)
            record['intersection'] = (p & g).sum((0,2,3)).tolist()
            record['union'] = (p | g).sum((0,2,3)).tolist()
        records.append(record)
        save_json(out/'progress.json', {'completed': len(records), 'total': len(dataset)})
        print(f'Predict {len(records)}/{len(dataset)} {sid}', flush=True)
    protocol = split_protocol(manifest)
    metadata = {'method': config['method'], 'dataset': config['dataset'], 'split': split,
        'split_protocol': protocol,
        'checkpoint_origin': ck.get('origin', 'local staged training'),
        'scored': score, 'limited': limit is not None or bool(protocol.get('limited')),  'count': len(records), 'grid': dataset.grid,
        'image_only': True, 'checkpoint_sha256': sha256(checkpoint),
        'manifest_sha256': sha256(manifest), 'allow_incomplete': allow_incomplete, 'records': records}
    if score:
        intersection = np.sum([r['intersection'] for r in records], axis=0)
        union = np.sum([r['union'] for r in records], axis=0)
        metadata['iou'] = [float(i/u) if u else None for i,u in zip(intersection,union)]
    save_json(out/'evaluation.json', metadata)
    write_prediction_report(out, dataset, metadata)
    return out/'evaluation.json'


def export_mia(config, out):
    """Unmodified author mapper weights, no local fine-tuning or claimed training."""
    if config['vision'].get('surround') == 'hdmapnet_dino':
        raise ValueError('HDMapNet-DINO has a new view transform: train it first; export-mia cannot export untrained surround weights as pretrained')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    config['grid'] = dict(config['dataset_protocol']['grid'])
    pipeline = Pipeline(config).eval()
    atomic_checkpoint(out, {'format_version': 2, 'config': config,
        'method': pipeline.method.state_dict(), 'vision': pipeline.vision.state_dict(),
        'stage': 'map', 'epoch': 0, 'step': 0, 'completed_stages': ['map'],
        'origin': 'original MIA pretrained mapper; zero local training updates',
        'manifest_sha256': None})
    return out
