"""osmgen: setup → preprocess → train → evaluate/predict."""
import argparse
import json
import os
from pathlib import Path
from .config import METHODS, DATASETS, load_config


def manifest_path(value):
    path = Path(value)
    return path/'manifest.jsonl' if path.is_dir() else path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    s = commands.add_parser('setup', help='Pinned official source checkouts and weights')
    s.add_argument('--method', choices=('all',)+METHODS, default='all')
    s.add_argument('--config')
    d = commands.add_parser('preprocess', help='Raw camera data and OSM to paired native six-layer labels')
    d.add_argument('--dataset', required=True, choices=DATASETS)
    d.add_argument('--raw-root', required=True, type=Path)
    d.add_argument('--out', required=True, type=Path)
    d.add_argument('--splits', help='Scene split JSON; nuScenes also supports official')
    osm = d.add_mutually_exclusive_group()
    osm.add_argument('--osm', type=Path, help='Local complete OSM XML; omitted: fetch per-scene bounding boxes')
    osm.add_argument('--osm-map', type=Path, help='JSON mapping region/location to complete OSM XML path')
    d.add_argument('--version', default='v1.0-mini')
    d.add_argument('--frame-stride', type=int, default=1)
    d.add_argument('--max-frames', type=int)
    d.add_argument('--reference-gps', type=Path)
    d.add_argument('--gps-files', type=Path, help='JSON mapping Boreas sequence to GPS CSV')
    d.add_argument('--georef-mode', default='official_spherical')
    d.add_argument('--georef-file', type=Path)
    d.add_argument('--osm-provider', choices=('overpass','osm-api'), default='overpass')
    d.add_argument('--osm-endpoint', default='https://overpass-api.de/api/interpreter')
    d.add_argument('--max-stars', type=int)
    d.add_argument('--vertex-sigma-m', type=float, default=2.5)
    d.add_argument('--strict-region-holdout', action='store_true')
    d.add_argument('--config')
    b = commands.add_parser('export-mia', help='Export the original pretrained MIA mapper as a common inference checkpoint')
    b.add_argument('--dataset', required=True, choices=DATASETS)
    b.add_argument('--out', required=True)
    b.add_argument('--config')
    t = commands.add_parser('train', help='Train full methods; staged methods default to all stages')
    t.add_argument('--method', choices=METHODS, required=True)
    t.add_argument('--dataset', choices=DATASETS, required=True)
    t.add_argument('--data', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--config')
    t.add_argument('--device', default='auto')
    t.add_argument('--stage', choices=('all','codec','generator','structure','map'), default='all')
    t.add_argument('--epochs', type=int)
    t.add_argument('--batch-size', type=int)
    t.add_argument('--lr', type=float)
    t.add_argument('--workers', type=int)
    t.add_argument('--threads', type=int)
    t.add_argument('--seed', type=int)
    t.add_argument('--resume', action='store_true')
    t.add_argument('--init', help='Prior completed stage checkpoint')
    t.add_argument('--max-steps', type=int, help='Software smoke budget; marks output incomplete')
    for name in ('evaluate','predict'):
        e = commands.add_parser(name, help='Score labeled data' if name=='evaluate' else 'Image-only prediction without reading GT')
        e.add_argument('--checkpoint', required=True)
        e.add_argument('--data', required=True)
        e.add_argument('--out', required=True)
        e.add_argument('--split', choices=('train','val','test'), default='test')
        e.add_argument('--device', default='auto')
        e.add_argument('--steps', type=int)
        e.add_argument('--limit', type=int, help='Diagnostic subset only; report marks it limited')
        e.add_argument('--config', help='Override asset locations when moving checkpoint to a server')
        e.add_argument('--allow-incomplete', action='store_true', help='Smoke/debug checkpoint, not trained performance')
    a = commands.add_parser('audit', help='Validate prepared geometry, labels and image paths')
    a.add_argument('--data', required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'setup':
        from .assets import setup
        config = load_config('mia' if args.method == 'all' else args.method, 'kitti', args.config)
        print(json.dumps(setup(config,args.method), indent=2)); return
    if args.command == 'preprocess':
        config = load_config('mia',args.dataset,args.config)
        os.environ['MIA_REPO'] = config['assets']['mia_repo']
        os.environ['MAP_MACHINE_REPO'] = config['assets']['map_machine_repo']
        from .datasets import preprocess
        kwargs = {k:getattr(args,k) for k in ('version','frame_stride','reference_gps',
            'georef_mode','georef_file','osm_provider','osm_endpoint','vertex_sigma_m','strict_region_holdout')}
        if args.max_frames is not None:kwargs['max_frames']=args.max_frames
        if args.max_stars is not None:kwargs['max_stars']=args.max_stars
        if args.gps_files:kwargs['gps_files']=json.loads(args.gps_files.read_text())
        osm = json.loads(args.osm_map.read_text()) if args.osm_map else args.osm
        result = preprocess(args.dataset,args.raw_root,args.out,args.splits,osm,**kwargs)
        print(result); return
    if args.command == 'export-mia':
        from .engine import export_mia
        print(export_mia(load_config('mia', args.dataset, args.config), args.out)); return
    if args.command == 'train':
        from .engine import train
        config = load_config(args.method,args.dataset,args.config)
        for key in ('epochs','batch_size','lr','workers','threads','seed'):
            value=getattr(args,key)
            if value is not None:
                config['train'][key]=value
                if key == 'lr':config['train']['scale_lr']=False
                if key in ('epochs','lr'):
                    for stage_config in config['train'].get('stages',{}).values():
                        stage_config[key]=value
                        if key == 'lr':stage_config['scale_lr']=False
        print(train(config,manifest_path(args.data),args.out,args.device,args.stage,
                    args.resume,args.init,args.max_steps)); return
    if args.command in ('evaluate','predict'):
        from .engine import evaluate
        overrides=None
        if args.config:
            import yaml
            overrides=(yaml.safe_load(Path(args.config).read_text()) or {}).get('assets',{})
            overrides={k:str(Path(os.path.expandvars(v)).expanduser().resolve()) if not k.endswith('sha256') else v
                       for k,v in overrides.items()}
        print(evaluate(args.checkpoint,manifest_path(args.data),args.out,args.split,args.device,
            args.steps,args.command=='evaluate',args.limit,overrides,args.allow_incomplete)); return
    if args.command == 'audit':
        from .manifest import read_records, PreparedDataset
        path=manifest_path(args.data); rows=list(read_records(path)); counts={}
        for split in ('train','val','test'):
            if not any(r['split']==split for r in rows):continue
            data=PreparedDataset(path,split)
            for i in range(len(data)):
                item=data[i]
                for view in item['views']:
                    if not Path(view['image']).is_file():raise FileNotFoundError(view['image'])
            counts[split]=len(data)
        print(json.dumps({'status':'passed','counts':counts,'grid':rows[0]['grid']},indent=2))


if __name__ == '__main__':
    main()
