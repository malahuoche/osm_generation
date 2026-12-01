# 数据下载与预处理

保留各数据集官方目录。程序直接读取原始图片、标定和位姿，自动下载对应OSM，生成四种方法共用的六层标签；不需要先制作地图、改图片名或手工写manifest。

## KITTI Raw：单前视图

从 [KITTI Raw官网](https://www.cvlibs.net/datasets/kitti/raw_data.php) 下载 **synced+rectified** 序列及对应日期的 calibration。使用左彩色相机 `image_02`；需要OXTS和时间戳，不需要点云。

```text
/data/kitti/
└── 2011_09_26/
    ├── calib_cam_to_cam.txt / calib_imu_to_velo.txt / calib_velo_to_cam.txt
    └── 2011_09_26_drive_0005_sync/
        ├── image_02/
        │   ├── data/0000000000.png
        │   └── timestamps.txt
        └── oxts/
            ├── data/0000000000.txt
            └── timestamps.txt
```

```bash
python -m bev_osm preprocess --dataset kitti \
  --raw-root /data/kitti --out data/prepared/kitti
```

`--raw-root`指向日期文件夹的父目录，不能指向某一序列。代码使用发布的rectified内参、完整相机基线及同帧号OXTS，不重复去畸变；相机/OXTS记录时间相差超过50ms会明确拒绝。

## Boreas：单前视图

按 [Boreas官方说明](https://github.com/utiasASRL/pyboreas#download-instructions) 下载 `camera`、`calib`、`applanix`。完整目录中的其他传感器可以保留，程序不读取它们。

```text
/data/boreas/
├── boreas-2020-11-26-13-58/
│   └── applanix/gps_post_process.csv       # 所有序列共用的地理参考
└── boreas-2021-01-26-11-22/
    ├── camera/<微秒时间戳>.png
    ├── calib/{P_camera,T_camera_lidar,T_applanix_lidar}.txt
    └── applanix/
        ├── camera_poses.csv
        └── gps_post_process.csv
```

每个训练/验证/测试序列都需三份标定、相机位姿及GPS；参考序列仅作地理参考时只需GPS，参与训练时也需完整相机文件。

```bash
python -m bev_osm preprocess --dataset boreas \
  --raw-root /data/boreas --out data/prepared/boreas
```

[官方格式说明](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md) 中的图片已校正；带lidar字样的矩阵仅作静态标定，不读取点云。所有序列使用共享地理参考，不能换成各自的GPS原点。

仅缺参考GPS时可取官方公开文件：

```bash
aws s3 cp s3://boreas/boreas-2020-11-26-13-58/applanix/gps_post_process.csv \
  /data/boreas/boreas-2020-11-26-13-58/applanix/gps_post_process.csv --no-sign-request
```

GPS在其他位置时用 `--reference-gps FILE` 和 `--gps-files FILE.json`（`{序列名: GPS路径}`）。旧版0安装倾角产物需重做，见 [标定核查](sensor-validation.md)。

## nuScenes：六相机

从 [nuScenes官网](https://www.nuscenes.org/nuscenes#download) 下载所选版本的 **samples相机图像和metadata**，解压到同一个根目录。先检查流程可用 [官方mini归档](https://www.nuscenes.org/data/v1.0-mini.tgz)。不需要LiDAR/radar、sweeps或map expansion来生成本任务的OSM标签。

```text
/data/nuscenes/
├── samples/
│   ├── CAM_FRONT/*.jpg
│   ├── CAM_FRONT_RIGHT/*.jpg
│   ├── CAM_BACK_RIGHT/*.jpg
│   ├── CAM_BACK/*.jpg
│   ├── CAM_BACK_LEFT/*.jpg
│   └── CAM_FRONT_LEFT/*.jpg
└── v1.0-trainval/                         # mini为v1.0-mini
    ├── sample.json / sample_data.json / scene.json / log.json
    └── sensor.json / calibrated_sensor.json / ego_pose.json
```

```bash
python -m bev_osm preprocess --dataset nuscenes \
  --raw-root /data/nuscenes --version v1.0-trainval --out data/prepared/nuscenes
```

mini将版本改为 `v1.0-mini`。六路图像按官方sample/keyframe关联，内外参来自 `calibrated_sensor`；缺视角或时间戳对应错误会报错。GT使用CAM_FRONT曝光时刻的位姿，模型只用静态外参融合六视图，不使用GT运动补偿。

默认地理桥接遵循 [官方export_poses](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/scripts/export_poses.py) 的球面公式。它是近似配准：实测例子的两轴格距为0.499602/0.497056m，非测绘级0.5m。已有独立控制点校正时可用 `--georef-mode corrected --georef-file FILE.json`，JSON按location记录 `map_to_epsg3857` 的2×3矩阵。误差范围见 [nuScenes验证记录](nuscenes-official-validation-20261201.md)。

## 训练、验证、测试划分

默认采用仓库内的固定TXT，不随机重新划分：

| 数据/版本 | 默认协议 | 划分 | 评估参数 |
|---|---|---|---|
| KITTI Raw | [monolayout_author](../configs/splits/kitti/monolayout_author/) | 30条train / 8条val序列，精确保留作者15167/2063帧；无test | `--split val` |
| Boreas | [public_pose_23_4_4](../configs/splits/boreas/public_pose_23_4_4/) | 23条train / 4条val / 4条test序列 | `--split test` |
| nuScenes trainval | [mia_roddick](../configs/splits/nuscenes/mia_roddick/) | 698个train / 148个val场景；无test | `--split val` |
| nuScenes mini | [official_mini](../configs/splits/nuscenes/official_mini/) | 8个train / 2个val场景；无test | `--split val` |

KITTI使用MonoLayout**发布代码的帧列表**，数量与论文文字不同，不套用MIA的KITTI-360划分。各协议的出处与哈希见对应目录README和 `sources.json`。

Boreas官方test不公开GT位姿，因此默认将31条有公开位姿的序列固定分成23/4/4；这是本项目适配，非官方OSM benchmark，也不是地理留出。原 [official_odometry](../configs/splits/boreas/official_odometry/) 列表保留为可选参考，缺位姿时不能生成GT。

缺少协议要求的序列/帧会报错。只检查已下载部分时加 `--allow-partial-split`，结果会明确标记为子集，不能报告为完整协议成绩。

自定义目录 `my-splits/` 内放 `train.txt`、`val.txt`、`test.txt`，没有的划分留空。每行是 `序列名` 或 `序列名 起点 终点`（含两端）。KITTI数字为帧号，Boreas为图片名的整数微秒时间戳，nuScenes只写 `scene-xxxx`。例如KITTI的 `train.txt`：

```text
2011_09_26_drive_0005_sync
2011_09_26_drive_0011_sync 0 100
```

```bash
python -m bev_osm preprocess --dataset kitti \
  --raw-root /data/kitti --out data/prepared/kitti-custom --splits my-splits
```

同一序列不能同时属于多个划分。可以复制并编辑内置TXT，实际列表哈希会记录在输出中；不要把修改后的列表称为原作者协议。nuScenes独立test需 `v1.0-test`，它默认使用官方test列表。序列互斥不自动保证地点互斥，研究跨地点泛化还需检查路线重叠。

## OSM下载与输出

默认不用传OSM参数。一条预处理命令完成：**核对原始文件 → 下载/缓存轨迹覆盖区域 → MIA原生六层渲染 → 结构标签 → 完整审计**。相邻帧共享空间块，不逐帧重复下载；重复运行相同命令复用已验证结果，中断后重跑复用有效缓存。

| 需要调整的情况 | 参数 |
|---|---|
| 指定共享地图缓存 | `--osm-cache /data/osm-cache` |
| 已下载后完全离线运行 | `--offline` |
| 已有完整OSM XML | `--osm /data/osm/region.osm` |
| 多地区各有XML | `--osm-map regions.json`，内容为 `{地区名: XML路径}` |
| 使用自建Overpass | `--osm-endpoint URL` |
| 每5帧取1帧 | `--frame-stride 5` |
| 只检查一帧链路 | `--max-frames 1`；不能作为完整训练/测试集 |

默认缓存位于输出父目录的 `.osm-cache/`。大范围超过公共服务下载上限时用区域XML或自建服务；`.osm.pbf`需先转为XML。OSM节点/关系不完整、缓存损坏、渲染范围超出已下载区域或网络失败会明确停止，不生成空白标签冒充完成。

输出包括 `manifest.jsonl`、`targets/`、`metadata/`、`osm/`；来源指纹与检查结果保存在JSON中，成功后才写 `complete.json`。

图片保留在原始目录并以绝对路径引用。换服务器或修改原始数据/参数时，选择新的输出目录重新预处理；不会覆盖另一份实验。

## 地图约定与验证

KITTI/Boreas为100×100、前50m/左右约25m，相机位于底部中央；nuScenes为200×200、四周约50m，自车位于中心。名义0.5m/格，前方朝上、右为+x。

六层为 `road, crossing, sidewalk, building, terrain, parking`，可重叠；白色表示未标注，`support`在单前视表示MIA投影覆盖，nuScenes为完整方形监督域；二者都不证明无遮挡可见。nuScenes旧数据需重新预处理到新目录，几何范围另存为 `projection_support`。

预处理同时生成DiffMap的真实OSM对象实例/道路切线、LDPoly的栅格轮廓顶点、Star的源道路共享节点；歧义区域屏蔽，FOV裁切边缘不当作真实轮廓。详细接口见 [输入协议](input-contract.md) 和 [方法说明](methods.md)。

当前OSM与历史影像可能不同时，且道路宽度由渲染规则给出，标签仍是弱参考。公共地图下载、引用完整和bbox覆盖不等于道路/建筑实测配准。已验证三数据集各一真实样本的自动OSM完整流程；记录见 [自动预处理实测](automatic-osm-validation.md)、[KITTI/Boreas投影核查](sensor-validation.md)、[nuScenes核查](nuscenes-official-validation-20261201.md)。
