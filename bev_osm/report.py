"""Render saved six-layer predictions without changing their geometry."""
from pathlib import Path
import html
import numpy as np
from PIL import Image, ImageDraw

COLORS = np.array([[75,75,75],[249,161,91],[232,194,98],[235,108,79],
                   [40,155,140],[200,200,200]], np.uint8)


def raster(values, support):
    rgb = np.full((*values.shape[-2:], 3), 255, np.uint8)
    for k in (4,5,0,2,1,3):
        rgb[values[k] >= .5] = COLORS[k]
    rgb[~support.astype(bool)] = (29,43,53)
    return Image.fromarray(rgb).resize((320,320), Image.Resampling.NEAREST)


def write_prediction_report(out, dataset, metadata):
    out = Path(out); folder = out/'figures'; folder.mkdir(exist_ok=True)
    page = ['<!doctype html><meta charset="utf-8"><title>OSM predictions</title>',
            '<style>body{max-width:1100px;margin:30px auto;font:16px system-ui;background:#f4f7fa;color:#243b4a}img{max-width:100%}summary{padding:12px;background:#dce7ed;cursor:pointer}table{border-collapse:collapse}td,th{border:1px solid #adbfc9;padding:8px}</style>',
            f'<h1>{html.escape(metadata["method"])} / {html.escape(metadata["dataset"])} / {html.escape(metadata["split"])}</h1>',
            '<p>Six independent layers; common threshold 0.5. Gray: road; yellow: pedestrian; orange: building; teal: terrain; light gray: parking; peach: crossing. Dark: geometric support outside. White: no active mapped class.</p>',
            '<p>RGB + static calibration only at inference. GT is shown only for comparison. '
            'No postprocessing, hole filling or polygon smoothing is applied.</p>']
    if metadata.get('checkpoint_origin'):
        page.append('<p>Checkpoint: '+html.escape(metadata['checkpoint_origin'])+'</p>')
    if metadata.get('limited') or metadata.get('allow_incomplete'):
        page.append('<p>Diagnostic subset or incomplete checkpoint; not a completed benchmark.</p>')
    if metadata.get('iou'):
        page.append('<p>Global IoU: ' + ' / '.join('--' if v is None else f'{100*v:.2f}%' for v in metadata['iou']) + '</p>')
    for record in metadata['records']:
        i = record['source_index']; item = dataset[i]
        with np.load(out/record['file'], allow_pickle=False) as a:
            prob, support = a['prob'], a['support'][0]
        cols = 3 if metadata['scored'] else 2
        canvas = Image.new('RGB', (cols*340,395), '#f4f7fa'); draw = ImageDraw.Draw(canvas)
        views = item['views']; side = 160 if len(views) > 1 else 320
        montage = Image.new('RGB',(320,320),'#e8edf0')
        for j, view in enumerate(views):
            with Image.open(view['image']) as opened:
                rgb = opened.convert('RGB'); rgb.thumbnail((side,100 if len(views)>1 else 320))
                x = (j%2)*160 if len(views)>1 else 0
                y = (j//2)*105 if len(views)>1 else (320-rgb.height)//2
                montage.paste(rgb,(x,y))
        panels = [('RGB (six views for nuScenes)',montage)]
        if metadata['scored']:
            panels.append(('OSM GT (reference only)',raster(item['target'].numpy(),support)))
        panels.append((metadata['method']+' prediction',raster(prob,support)))
        for k,(title,panel) in enumerate(panels):
            draw.text((k*340+10,5),title,fill='#243b4a')
            canvas.paste(panel,(k*340+10,28))
        grid=metadata['grid']
        draw.text((10,358),f'{grid["resolution"]} m/cell | forward up | {record["id"]}',fill='#243b4a')
        filename=f'{i:06d}.png'; canvas.save(folder/filename)
        page.append(f'<details {"open" if i==0 else ""}><summary>{i+1}: {html.escape(record["id"])}</summary><img loading="lazy" src="figures/{filename}"></details>')
    (out/'index.html').write_text('\n'.join(page))
