"""Inspect actual camera inputs, native OSM labels and projection conventions.

Direction-ray checks need no camera height. Metric ground-plane IPM is only
produced for an explicitly supplied height/plane assumption. IPM is never
presented as MIA's learned BEV or as proof of semantic/map accuracy.
"""
from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .manifest import read_records, sha256, save_json, CLASSES
from .datasets.geometry import grid_xy, projection_support
from .report import COLORS

DARK = np.array([29,43,53], np.uint8)
CAMERA_COLORS = ['#2986cc','#ed6a20','#a34bb5','#c14f56','#4da56c','#c6a226']


def intrinsic(view):
    """Undo the single COLMAP half-pixel offset stored by preprocessing."""
    fx,fy,cx,cy = view['camera']['params']
    return np.array([[fx,0,cx-.5],[0,fy,cy-.5],[0,0,1.]], dtype=float)


def level_to_camera(view):
    return Rotation.from_euler('ZX', view.get('roll_pitch_degrees',[0.,0.]), degrees=True).as_matrix()


def project_camera(points, view):
    points = np.asarray(points, dtype=float)
    homogeneous = points @ intrinsic(view).T
    depth = homogeneous[..., 2]
    uv = homogeneous[..., :2] / np.where(abs(depth[...,None]) > 1e-12, depth[...,None], np.nan)
    cam = view['camera']
    valid = (depth > 1e-6) & (uv[...,0] >= 0) & (uv[...,0] <= cam['width']-1) & (uv[...,1] >= 0) & (uv[...,1] <= cam['height']-1)
    return uv, valid


def direction_rays(view, yaw_degrees, down_degrees):
    yaw, down = np.broadcast_arrays(np.deg2rad(yaw_degrees),np.deg2rad(down_degrees))
    level = np.stack([np.sin(yaw)*np.cos(down),np.sin(down),np.cos(yaw)*np.cos(down)],-1)
    return level @ level_to_camera(view).T


def ground_projection(view, grid, *, camera_height_m=None, ground_z_ego=None):
    """Project metric grid onto raw RGB, requiring an explicit plane assumption."""
    xy = grid_xy(grid)
    if grid['frame'] == 'front_camera':
        if camera_height_m is None or not np.isfinite(camera_height_m) or camera_height_m <= 0:
            raise ValueError('Front-camera IPM needs an explicit positive camera_height_m; sensor lever-arm z is not camera ground height')
        points = np.stack([xy[...,0],np.full(xy.shape[:2],camera_height_m),xy[...,1]],-1)
        camera = points @ level_to_camera(view).T
        description = f'ASSUMED flat ground; camera height={camera_height_m:g} m'
    else:
        if ground_z_ego is None or not np.isfinite(ground_z_ego):
            raise ValueError('Surround IPM needs an explicit ground_z_ego; ego z=0 is not silently assumed to be the road')
        t = np.asarray(view['T_ego_camera'],float)
        if t[2,3] <= ground_z_ego:
            raise ValueError('Assumed ground must lie below each camera')
        ego = np.stack([xy[...,1],-xy[...,0],np.full(xy.shape[:2],ground_z_ego)],-1)
        camera = (ego-t[:3,3]) @ t[:3,:3]
        description = f'ASSUMED flat ground at ego z={ground_z_ego:g} m'
    uv,valid = project_camera(camera,view)
    return uv,valid,description


def sample_ipm(rgb, uv, valid):
    """Bilinear image resampling; returns a geometric diagnostic, not a model."""
    from scipy.ndimage import map_coordinates
    coords = np.stack([np.nan_to_num(uv[...,1],nan=-1e8),np.nan_to_num(uv[...,0],nan=-1e8)])
    out = np.stack([map_coordinates(rgb[...,c].astype(float),coords,order=1,mode='constant',cval=0) for c in range(3)],-1)
    out[~valid] = DARK
    return np.clip(out,0,255).astype(np.uint8)


def direction_roundtrip(view):
    rays = direction_rays(view,np.linspace(-30,30,17),np.linspace(4,28,17))
    uv,valid=project_camera(rays,view)
    rays=rays[valid];uv=uv[valid]
    if not len(uv):
        return {'probes':0,'max_ray_unit_vector_error':None,'max_reprojection_error_px':None}
    back=np.column_stack([uv,np.ones(len(uv))]) @ np.linalg.inv(intrinsic(view)).T
    a=rays/np.linalg.norm(rays,axis=1,keepdims=True);b=back/np.linalg.norm(back,axis=1,keepdims=True)
    uv2,_=project_camera(back,view)
    return {'probes':len(uv),'max_ray_unit_vector_error':float(np.max(np.linalg.norm(a-b,axis=1))),
            'max_reprojection_error_px':float(np.max(np.linalg.norm(uv2-uv,axis=1)))}


def ground_roundtrip(view, grid, uv, valid, camera_height_m=None, ground_z_ego=None):
    pixels=uv[valid]
    if not len(pixels):
        return {'probes':0,'max_ground_roundtrip_error_m':None}
    rays=np.column_stack([pixels,np.ones(len(pixels))]) @ np.linalg.inv(intrinsic(view)).T
    if grid['frame']=='front_camera':
        level=rays @ level_to_camera(view)
        points=level*(camera_height_m/level[:,1])[:,None]
        recovered=points[:,[0,2]]
    else:
        t=np.asarray(view['T_ego_camera'],float)
        ego_ray=rays @ t[:3,:3].T
        distance=(ground_z_ego-t[2,3])/ego_ray[:,2]
        points=t[:3,3]+distance[:,None]*ego_ray
        recovered=np.column_stack([-points[:,1],points[:,0]])
    expected=grid_xy(grid)[valid]
    return {'probes':len(pixels),'max_ground_roundtrip_error_m':float(np.linalg.norm(recovered-expected,axis=1).max())}


def layer_rgb(target, support=None):
    rgb=np.full((*target.shape[-2:],3),255,np.uint8)
    for channel in (4,5,0,2,1,3):
        rgb[target[channel]>=.5]=COLORS[channel]
    if support is not None:
        rgb[~np.asarray(support,bool)]=DARK
    return rgb


def feature_pca(features, support):
    """Per-sample PCA is a visualization of latent features, not RGB texture."""
    features=np.asarray(features,float);mask=np.asarray(support,bool)
    output=np.broadcast_to(DARK,(*mask.shape,3)).copy()
    if not mask.any():
        return output
    data=features[:,mask].T;mean=data.mean(0);centered=data-mean
    _,vectors=np.linalg.eigh(centered.T@centered/max(len(data),1));basis=vectors[:,-3:][:,::-1]
    for k in range(3):
        anchor=np.argmax(abs(basis[:,k]));basis[:,k]*=1 if basis[anchor,k]>=0 else -1
    color=centered@basis
    lo,hi=np.percentile(color,[2,98],axis=0);color=np.clip((color-lo)/np.maximum(hi-lo,1e-8),0,1)
    output[mask]=(color*255).astype(np.uint8)
    return output


def _matplotlib(out):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    return plt


def _extent(grid):
    d=grid['resolution'];h,w=grid['height'],grid['width'];r,c=grid['origin_row'],grid['origin_col']
    return ((-.5-c)*d,(w-.5-c)*d,(r-h+.5)*d,(r+.5)*d)


def _map_axis(ax,image,grid,title):
    extent=_extent(grid);ax.imshow(image,extent=extent,origin='upper',interpolation='nearest')
    ax.set_title(title,fontsize=10);ax.set_xlabel('right (m)',fontsize=9);ax.set_ylabel('forward (m)',fontsize=9)
    ax.set_xlim(extent[:2]);ax.set_ylim(min(extent[2],-2),extent[3]);ax.set_aspect('equal')
    ax.grid(alpha=.20,color='#7e8c99',linewidth=.5)
    ax.scatter([0],[0],s=30,c='#168de2',marker='o',edgecolors='white',linewidths=.6,zorder=10)
    ax.annotate('',xy=(0,5),xytext=(0,0),arrowprops=dict(arrowstyle='->',color='#168de2',lw=2),zorder=10)
    label='camera origin' if grid['frame']=='front_camera' else 'ego origin'
    ax.annotate(label,(0,0),xytext=(5,2),textcoords='offset points',fontsize=7,color='#147cb9',bbox=dict(fc='white',ec='none',alpha=.75,pad=1))


def _frusta(ax,row):
    grid=row['grid'];xy=grid_xy(grid)
    for j,view in enumerate(row['views']):
        mask=projection_support([view],grid)[0]
        color=CAMERA_COLORS[j%6]
        if mask.any() and not mask.all():
            ax.contour(xy[...,0],xy[...,1],mask.astype(float),levels=[.5],colors=[color],linewidths=1.1)
        if grid['frame']=='front_camera':
            camera=np.array([0.,0.]);forward=np.array([0.,1.])
        else:
            t=np.asarray(view['T_ego_camera']);f=t[:2,2]/np.linalg.norm(t[:2,2]);camera=np.array([-t[1,3],t[0,3]]);forward=np.array([-f[1],f[0]])
        ax.scatter(*camera,s=18,c=color,zorder=9)
        ax.arrow(*camera,*(forward*7),width=.18,head_width=1.2,color=color,zorder=9,length_includes_head=True)
        ax.plot([],[],color=color,label=view.get('channel','FRONT'))
    ax.legend(loc='upper left',fontsize=6,framealpha=.85,ncol=2 if len(row['views'])>1 else 1)


def _draw_directions(ax,view,rgb):
    ax.imshow(rgb);h,w=rgb.shape[:2]
    for yaw in (-40,-20,0,20,40):
        rays=direction_rays(view,np.full(200,yaw),np.linspace(-35,60,200));uv,valid=project_camera(rays,view)
        uv[~valid]=np.nan;ax.plot(uv[:,0],uv[:,1],c='#29e0e6',lw=1)
        ids=np.flatnonzero(valid)
        if len(ids):
            p=uv[ids[min(len(ids)-1,len(ids)//2)]];ax.text(*p,f'{yaw:+} deg',color='white',fontsize=7,bbox=dict(fc='#124751',alpha=.8,pad=1))
    for down in (0,10,20,30):
        rays=direction_rays(view,np.linspace(-80,80,300),np.full(300,down));uv,valid=project_camera(rays,view)
        uv[~valid]=np.nan;ax.plot(uv[:,0],uv[:,1],c='#f4d35e' if down==0 else '#f9a160',lw=1)
        ids=np.flatnonzero(valid)
        if len(ids):
            p=uv[ids[min(len(ids)-1,len(ids)//4)]];ax.text(*p,f'down {down} deg',fontsize=7,color='white',bbox=dict(fc='#714a22',alpha=.8,pad=1))
    ax.set_xlim(0,w-1);ax.set_ylim(h-1,0);ax.axis('off')


def _draw_ground_grid(ax,view,rgb,grid,uv,valid):
    ax.imshow(rgb);h,w=rgb.shape[:2];step=max(1,int(round(5/grid['resolution'])))
    for axis in (0,1):
        for index in range(0,uv.shape[axis],step):
            line=uv[index,:,:].copy() if axis==0 else uv[:,index,:].copy()
            good=valid[index,:] if axis==0 else valid[:,index]
            line[~good]=np.nan;ax.plot(line[:,0],line[:,1],c='#22ecdf',linewidth=.65)
    ax.set_xlim(0,w-1);ax.set_ylim(h-1,0);ax.axis('off')


def _legend(fig):
    from matplotlib.patches import Patch
    handles=[Patch(facecolor=COLORS[k]/255,label=CLASSES[k]) for k in range(6)]
    handles += [Patch(facecolor='white',edgecolor='#777',label='no active OSM class (not proven free space)'),Patch(facecolor=DARK/255,label='outside displayed support')]
    fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=8,frameon=False)


def _official_grid_check(model=None):
    if model is None:
        return None
    if getattr(model, 'surround_mode', 'mia_warp') == 'hdmapnet_dino':
        return {'source':'HDMapNet-style learned metric view transform; native MIA polar grid is bypassed',
                'output_resolution_m':.5,'output_extent_m':100}
    from .datasets.geometry import FRONT_GRID
    actual=model.mapper.projection_bev.grid_xz.detach().cpu().numpy()[:,:-1]
    return {'max_grid_coordinate_error_m':float(abs(actual-grid_xy(FRONT_GRID)).max()),
            'source':'full official MIA CartesianProjection.grid_xz, last column cropped'}


def inspect_dataset(manifest,out,split=None,limit=3,*,with_features=False,config=None,device='cpu',
                    camera_height_m=None,ground_z_ego=None):
    """Write HTML and real-image PNG diagnostics, optionally full MIA features.

    Height/ground values are explicit diagnostic assumptions and must not be
    obtained from a target-map trajectory. Defaults produce angular checks,
    never a fabricated metric ground projection. Returned path is index.html.
    """
    manifest=Path(manifest).expanduser().resolve()
    if manifest.is_dir():manifest=manifest/'manifest.jsonl'
    out=Path(out).expanduser().resolve()
    if limit is None or int(limit)!=limit or limit<1:raise ValueError('limit must be a positive integer')
    if split not in (None,'train','val','test'):raise ValueError('split must be train, val, test, or omitted')
    rows=[r for r in read_records(manifest) if split is None or r['split']==split][:int(limit)]
    if not rows:raise ValueError('No samples match the inspection selection')
    if len({r['dataset'] for r in rows})!=1:raise ValueError('Inspect one dataset at a time')
    if rows[0]['grid']['frame']=='front_camera' and ground_z_ego is not None:
        raise ValueError('Front-camera grids use camera_height_m, not ground_z_ego')
    if rows[0]['grid']['frame']=='ego' and camera_height_m is not None:
        raise ValueError('Surround ego grids use ground_z_ego, not one shared camera_height_m')
    if camera_height_m is not None and (not np.isfinite(camera_height_m) or camera_height_m<=0):
        raise ValueError('camera_height_m must be a finite positive explicit assumption')
    if ground_z_ego is not None and not np.isfinite(ground_z_ego):
        raise ValueError('ground_z_ego must be finite')
    if out.exists() and any(out.iterdir()):
        marker=out/'inspection.json'
        if not marker.exists() or json.loads(marker.read_text()).get('manifest')!=str(manifest):
            raise FileExistsError('Inspection output contains unrelated files; choose a fresh directory')
    out.mkdir(parents=True,exist_ok=True);plt=_matplotlib(out)
    model=None
    if with_features:
        from .vision import MIAVision
        from .config import load_config
        from .engine import choose_device
        cfg=config if isinstance(config,dict) else load_config('mia',rows[0]['dataset'],config)
        model=MIAVision(cfg['assets']['mia_repo'],cfg['assets']['mia_checkpoint'],trainable='frozen',threads=int(cfg['train']['threads']), surround=cfg['vision'].get('surround','mia_warp'))
        model.discard_decoder();model.to(choose_device(device)).eval()
    learned = model is not None and model.surround_mode == 'hdmapnet_dino'
    report={'manifest':str(manifest),'manifest_sha256':sha256(manifest),'dataset':rows[0]['dataset'],
            'with_features':with_features,'frontend':model.surround_mode if model is not None else None,
            'view_transform_trained':False if learned else None,'camera_height_m_assumption':camera_height_m,'ground_z_ego_assumption':ground_z_ego,
            'scope':'Reading and projection diagnostics, not model performance or surveyed OSM alignment',
            'official_grid_check':_official_grid_check(model),
            'feature_extractor_provenance':model.provenance if model is not None else None,'records':[]}
    page=['<!doctype html><meta charset="utf-8"><title>Dataset input inspection</title>',
          '<style>body{max-width:1500px;margin:30px auto;padding:0 18px;font:16px system-ui;background:#f3f6f8;color:#243b4a}img{width:100%;height:auto}section{background:white;padding:20px;margin:22px 0;border-radius:12px}p{line-height:1.65}.note{background:#eaf0f5;padding:14px}summary{cursor:pointer;padding:10px}code{overflow-wrap:anywhere}</style>',
          f'<h1>{html.escape(rows[0]["dataset"])}：实际输入、OSM栅格与投影检查</h1>',
          '<p class="note">真实RGB和磁盘中的原生六层OSM标签；没有生成示意地图。蓝箭头表示地图前方，原点位置明确标出。白色是没有任何已标注类别，不等于空地；深色是当前展示支持域外。六层独立保存，合成颜色按固定顺序覆盖。</p>',
          '<p>角域检查只使用相机内参和静态安装校正；黄色线是静态校正参考水平线，不是从图片测得的地平线。没有可靠相机离地高度时，单靠这条线无法确定米制地面落点。未使用逐帧GT姿态补偿。</p>']
    if learned:page.append('<p><b>HDMapNet-DINO：DINO使用MIA预训练权重，视角MLP尚未训练。本图仅检查计算域和接口，不能证明地图精度。完整方形不等于全部可观测。</b></p>')
    if with_features and not learned:page.append('<p>“MIA feature PCA”来自完整官方MIA网络的真实BEV特征。颜色只显示潜在特征差别，不是RGB俯视图或语义类别；不同样例的PCA颜色不具备固定语义。“Actual MIA support”是作者投影层返回的有效域，不是遮挡可见性。</p>')
    for number,row in enumerate(rows):
        from .data_audit import validate_visual_record
        validate_visual_record(row)
        prefix=f'{number:03d}';folder=out/prefix;folder.mkdir(exist_ok=True)
        with np.load(row['target'],allow_pickle=False) as src:
            target=src['target'].copy();stored_support=src['support'].copy()
            stored_valid=src['target_valid'].copy() if 'target_valid' in src else stored_support
        expected_mask=(1,row['grid']['height'],row['grid']['width'])
        if stored_support.shape!=expected_mask or stored_valid.shape!=expected_mask or not np.isin(stored_support,[0,1]).all() or not np.isin(stored_valid,[0,1]).all():
            raise ValueError('Inspection requires binary 1xHxW support / target_valid masks')
        support=stored_support[0].astype(bool);label_valid=stored_valid[0].astype(bool)
        grid=row['grid']
        if target.shape!=(6,grid['height'],grid['width']) or not np.isin(target,[0,1]).all():raise ValueError('Inspection requires actual binary native6 labels')
        rgb=[]
        for view in row['views']:
            with Image.open(view['image']) as opened:
                rgb.append(np.array(opened.convert('RGB')))
        front=next((i for i,v in enumerate(row['views']) if v.get('channel')=='CAM_FRONT'),0)
        details={'id':row['id'],'split':row['split'],'grid':grid,'target_sha256':sha256(row['target']),
                 'six_layer_pixels':target.sum((1,2)).tolist(),'stored_support_cells':int(support.sum()),
                 'target_valid_cells':int(label_valid.sum()),'views':[],'main_image':f'{prefix}/main.png'}
        actual_support=features=None
        if model is not None:
            import torch
            cleanviews=[{key:v[key] for key in ('image','camera','roll_pitch_degrees','T_ego_camera','channel') if key in v} for v in row['views']]
            with torch.no_grad():condition=model({'views':[cleanviews],'grid':grid})
            features=condition['bev'][0].detach().cpu().numpy();actual_support=condition['support'][0,0].detach().cpu().numpy().astype(bool)
            if not np.isfinite(features).all():raise FloatingPointError('Nonfinite official MIA features')
            np.savez_compressed(folder/'actual-mia-features.npz',bev=features,support=actual_support)
            details['actual_frontend' if learned else 'actual_mia']={'feature_shape':list(features.shape),'support_cells':int(actual_support.sum()),
                'metadata_excludes_author_cells':int((actual_support&~support).sum()),
                'metadata_extra_cells':int((support&~actual_support).sum())}
        ncols=3 if with_features else 2
        fig,axes=plt.subplots(2,ncols,figsize=(15 if with_features else 12,10));axes=axes.ravel()
        axes[0].imshow(rgb[front]);axes[0].axis('off');axes[0].set_title('Actual raw front RGB',fontsize=10)
        _map_axis(axes[1],layer_rgb(target),grid,'Stored OSM: native 6-layer composite')
        _map_axis(axes[2],layer_rgb(target,support&label_valid),grid,'OSM within stored projection / label support')
        _draw_directions(axes[3],row['views'][front],rgb[front]);axes[3].set_title('Static angular-ray check; no ground distance assumed',fontsize=10)
        if with_features:
            support_image=np.broadcast_to(DARK,(*actual_support.shape,3)).copy();support_image[actual_support]=[65,172,116]
            _map_axis(axes[4],support_image,grid,'Learned output domain; NOT visibility' if learned else 'Actual MIA support (green); not visibility')
            _map_axis(axes[5],feature_pca(features,actual_support),grid,'Untrained view transform PCA; NOT semantics' if learned else 'Actual MIA feature PCA (not semantic / RGB)')
        fig.suptitle(row['dataset']+' | '+row['id']+'\n'+f'{grid["resolution"]:g} m/cell; forward up; labels are OSM weak references',fontsize=11)
        _legend(fig);fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(folder/'main.png',dpi=150);plt.close(fig)
        blank=np.full((grid['height'],grid['width'],3),240,np.uint8)
        fig,ax=plt.subplots(figsize=(7,7));_map_axis(ax,blank,grid,'Static camera frusta; nominal 50 m local range');_frusta(ax,row)
        fig.tight_layout();fig.savefig(folder/'frusta.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(13,8))
        for k,ax in enumerate(axes.ravel()):
            one=np.full((*target.shape[1:],3),255,np.uint8);one[target[k].astype(bool)]=COLORS[k]
            _map_axis(ax,one,grid,f'{CLASSES[k]}: {int(target[k].sum())} stored pixels')
        fig.suptitle('Six independent stored GT layers; overlap is preserved',fontsize=12);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(folder/'six-layers.png',dpi=130);plt.close(fig)
        viewrows=math.ceil(len(row['views'])/2);viewcols=min(2,len(row['views']))
        fig,axes=plt.subplots(viewrows,viewcols,figsize=(14,viewrows*4),squeeze=False)
        for j,(view,image) in enumerate(zip(row['views'],rgb)):
            ax=axes.ravel()[j];_draw_directions(ax,view,image)
            label=view.get('channel','FRONT');rp=view.get('roll_pitch_degrees',[0,0])
            ax.set_title(f'{label} | static roll/pitch {rp[0]:+.3f}, {rp[1]:+.3f} deg\nDirection angles only; ground distance is not determined',fontsize=9)
            details['views'].append({'channel':label,'image':view['image'],'image_size':list(image.shape[1::-1]),
                'roll_pitch_degrees':rp,'projection_ray_check':direction_roundtrip(view)})
        for ax in axes.ravel()[len(row['views']):]:ax.axis('off')
        fig.tight_layout();fig.savefig(folder/'angular-check.png',dpi=130);plt.close(fig)
        do_ground=camera_height_m is not None if grid['frame']=='front_camera' else ground_z_ego is not None
        if do_ground:
            checks=[]
            fig,axes=plt.subplots(len(row['views']),2,figsize=(13,len(row['views'])*4),squeeze=False)
            for j,(view,image) in enumerate(zip(row['views'],rgb)):
                uv,valid,assumption=ground_projection(view,grid,camera_height_m=camera_height_m,ground_z_ego=ground_z_ego)
                ipm=sample_ipm(image,uv,valid)
                _draw_ground_grid(axes[j,0],view,image,grid,uv,valid)
                axes[j,0].set_title(view.get('channel','FRONT')+' | 5 m metric grid under stated assumption',fontsize=9)
                _map_axis(axes[j,1],ipm,grid,'Geometric RGB IPM, NOT learned MIA BEV\n'+assumption)
                checks.append(dict(channel=view.get('channel','FRONT'),assumption=assumption,valid_cells=int(valid.sum()),
                    **ground_roundtrip(view,grid,uv,valid,camera_height_m,ground_z_ego)))
            fig.tight_layout();fig.savefig(folder/'assumed-ground-ipm.png',dpi=130);plt.close(fig)
            details['ground_ipm']=checks
        save_json(folder/'checks.json',details);report['records'].append(details)
        page.append(f'<section><h2>{number+1}. {html.escape(row["id"])}</h2><p>split: <b>{html.escape(row["split"])}</b>；固定顺序前{len(rows)}例，没有按效果筛选。</p><img src="{prefix}/main.png">')
        page.append(f'<details><summary>每个相机的静态朝向、位置和水平视锥</summary><img style="max-width:850px" src="{prefix}/frusta.png"></details>')
        page.append(f'<h3>原始RGB上的静态方向角核查</h3><img src="{prefix}/angular-check.png"><p>青色线：左右方位角；橙色线：相机水平化参考系中的向下角；黄色：该参考系0°线。它们是标定探针，不是图像识别出的道路、建筑边界或实测地平线。</p>')
        if do_ground:
            page.append(f'<h3>显式平地/高度假设下的米制回投与IPM</h3><p class="note">以下使用用户明确给出的高度/地平面假设，不是逐帧测得的路面。建筑墙面、车辆和坡道会被错误拉伸，这是平面IPM的限制。多视角图未补偿曝光时差。</p><img src="{prefix}/assumed-ground-ipm.png">')
        else:page.append('<p class="note">没有提供可靠的相机离地高度/地面平面，因此没有伪造米制RGB-IPM。标定矩阵的平移z是传感器相对参考坐标的距离，不能直接当作离地高度。</p>')
        page.append(f'<details><summary>查看六个独立GT通道</summary><img src="{prefix}/six-layers.png"></details>')
        page.append('<details><summary>数值核查和输入信息</summary><p>解析投影往返验证坐标计算是否一致，不是与实测道路/建筑位置的精度比较。</p><pre>'+html.escape(json.dumps(details,ensure_ascii=False,indent=2))+'</pre></details></section>')
    page.append('<p>结论范围：图像、标签、朝向、格距和计算支持域可以据此核查；OSM缺失、年代差异、渲染道路宽度和真实相机动态倾斜仍可能造成几何误差。是否恢复正确道路/建筑，需要与独立观测和测试标签继续比较。</p>')
    save_json(out/'inspection.json',report);(out/'index.html').write_text('\n'.join(page),encoding='utf-8')
    return out/'index.html'
