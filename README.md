# Camera → OSM

输入相机图像与静态标定，生成六层OSM栅格。KITTI/Boreas使用单前视图，nuScenes使用六相机；OSM和数据集位姿只用于离线生成GT，推理不输入地图或LiDAR。

图像编码统一使用MIA的DINOv2。nuScenes采用HDMapNet式可学习视角变换与环视max融合，输出前后左右各50m（200×200）；KITTI/Boreas保留MIA单前视投影。环视新增模块需要训练，详见[环视适配](docs/surround.md)。

## 1. 安装

在已有PyTorch/torchvision的环境、仓库根目录执行：

```bash
sudo apt-get install -y libcairo2-dev pkg-config python3-dev
pip install -e '.[geo,nuscenes]'
python -m bev_osm setup --method all
```

已安装Cairo可跳过第一行；macOS用 `brew install cairo pkg-config`。已测试Python 3.12、PyTorch 2.5.1 / torchvision 0.20.1。`setup`下载固定版本源码及模型权重，不下载原始数据；已有资产路径可通过 [server.example.yaml](configs/server.example.yaml) 配置。

## 2. 预处理

保留官网下载后的目录，不改图片名、不转换成自定义原始数据格式：

```text
/data/kitti/2011_09_26/
  calib_*.txt
  2011_09_26_drive_0005_sync/{image_02,oxts}/
/data/boreas/boreas-2020-11-26-13-58/
  camera/  calib/  applanix/
/data/nuscenes/
  samples/CAM_*/
  v1.0-trainval/*.json
```

下载哪些文件、划分TXT和目录详情见 [datasets.md](docs/datasets.md)。原始数据准备好后执行对应的一条命令，**自动下载OSM、渲染六层GT并检查数据**：

```bash
python -m bev_osm preprocess --dataset kitti --raw-root /data/kitti --out data/prepared/kitti
python -m bev_osm preprocess --dataset boreas --raw-root /data/boreas --out data/prepared/boreas
python -m bev_osm preprocess --dataset nuscenes --raw-root /data/nuscenes --version v1.0-trainval --out data/prepared/nuscenes
```

默认划分：KITTI用MonoLayout作者train/val，nuScenes用MIA/Roddick train/val，Boreas用公开位姿序列的固定23/4/4划分。自定义划分传 `--splits /path/to/splits` 的TXT目录，详见 [数据说明](docs/datasets.md#训练验证测试划分)。缺少协议要求的数据会报错；仅检查已下载子集时显式加 `--allow-partial-split`。重复执行相同命令会复用结果。

## 3. 训练

```bash
python -m bev_osm train --method mia --dataset kitti \
  --data data/prepared/kitti --out runs/mia-kitti --device cuda
```

改 `--method` 选择方法，改 `--dataset` 和 `--data` 切换数据集：

| method | 模型 |
|---|---|
| `mia` | MIA decoder微调；单前视保留官方mapper |
| `diffmap` | 地图VQ + BEV条件双分支扩散 |
| `ldpoly` | 作者CEFM网络 + mask/vertex双潜变量扩散 |
| `star` | 路口星形FM + MIA地图解码器 |

默认自动运行全部阶段：DiffMap为codec→generator，Star为structure→map。调轮数、batch、续训及原版MIA对照见 [training.md](docs/training.md)。DiffMap采用公开论文机制的独立实现，未取得作者完整配置；实现边界和显存需求见 [方法说明](docs/methods.md)。

## 4. 测试与查看结果

```bash
python -m bev_osm evaluate --checkpoint runs/mia-kitti/last.pt \
  --data data/prepared/kitti --split val --out runs/val-mia-kitti --device cuda
python -m bev_osm predict --checkpoint runs/mia-kitti/last.pt \
  --data data/prepared/kitti --split val --out runs/predict-mia-kitti --device cuda
python -m bev_osm inspect --data data/prepared/kitti --out runs/inspect-kitti --limit 3 --features --device cuda
```

`evaluate`评分，`predict`不读取GT；打开输出目录的 `index.html` 查看RGB/地图，六层概率在 `predictions/`。KITTI和nuScenes开发评估用 `--split val`，Boreas默认用 `--split test`。`inspect`检查原图、GT和投影，不训练模型。

六层顺序：道路、人行横道、人行道、建筑、地形、停车场；允许重叠。前视网格100×100，环视200×200，名义0.5m/格、前方朝上。OSM是弱参考，缺失或年代变化不等于模型错误。

[数据说明](docs/datasets.md) · [训练参数](docs/training.md) · [输入协议](docs/input-contract.md) · [方法细节](docs/methods.md) · [验证记录](docs/validation.md) · [第三方许可](THIRD_PARTY.md)
