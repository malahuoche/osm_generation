# Camera → OSM：四方法统一训练工程

仅保留 **MIA、DiffMap、LDPoly、星形图（Star FM）**。输入是相机图像和静态标定；OSM 栅格只作训练监督/评估参考，**推理不输入 OSM、GPS、真实路口或建筑轮廓，也不使用 LiDAR 点云**。

| `--method` | 实际方法 | 默认训练 |
|---|---|---|
| `mia` | 官方完整 MIA BEV 提取器 + 官方六层 mapper | 50 epoch 微调；也可直接导出原作者预训练 mapper |
| `diffmap` | 完整 VQ-f8 + BEV 空间拼接/cross-attention + clean/noise 双分支 + DDM 采样 | codec 30 epoch → generator 30 epoch |
| `ldpoly` | 作者完整192宽度 CEFM U-Net + 完整预训练 KL-f8 + mask/vertex 双潜变量 + 四项 L1 + EMA/DDIM | 850 epoch；原仓库 warmup 设置 |
| `star` | 原星形 FM → 三通道结构提示 → 完整 MIA decoder 三尺度注入 | structure → map，两阶段各50 epoch作为服务器起始预算 |

**没有 compact/tiny 模型入口。** LDPoly 使用固定版本作者代码；DiffMap 的完整作者训练实现/网络宽度尚未公开核实，因此是保留论文机制的独立完整实现，采用明确记录的完整 LDM 参考参数，不能称为作者代码逐参数复现或已达到论文精度。任务迁移细节、参数量和采样公式见 [方法说明](docs/methods.md)；[MIA/星形说明](docs/mia-star.md)。

## 1. 服务器安装

在仓库根目录执行。支持 Python 3.10–3.12，建议新建 Python 3.11 环境。

```bash
git clone https://github.com/malahuoche/osm_generation.git
cd osm_generation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Ubuntu 的原生地图渲染需要 Cairo：

```bash
sudo apt-get update
sudo apt-get install -y libcairo2-dev pkg-config python3-dev
```

先安装相互匹配的 PyTorch/torchvision。例如支持 CUDA 12.4 的服务器：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -e '.[geo,nuscenes]'
python -m bev_osm setup --method all
python -m bev_osm --help
```

CUDA 版本应与服务器驱动能力匹配；其他官方构建见 [PyTorch 对应版本安装命令](https://pytorch.org/get-started/previous-versions/#v251)。CPU 检查可将 wheel 地址改为 `https://download.pytorch.org/whl/cpu`。不要混装其他版本 torchvision；会导致 `torchvision::nms` 或二进制接口错误。

`osmgen` 与 `python -m bev_osm` 完全等价。采用 `pip install -e`，配置直接读取仓库 `configs/`；请保留完整仓库，当前不提供独立 wheel 分发。

`setup` 下载并锁定：

- 官方 MIA 源码、mapper-excl-ood 权重；
- MIA 配套 MapMachine 渲染引擎；
- LDPoly 官方源码（DiffMap 也复用其中完整 LDM 组件）；
- 官方 KL-f8 预训练权重，仅 LDPoly 需要。

源码提交与权重 SHA256 都会校验；已有目录版本不对会报错，不覆盖用户修改。**setup 不下载 KITTI/Boreas/nuScenes 原始数据。** 已有权重/源码可在 [配置示例](configs/server.example.yaml) 中指定路径，并将 `--config my-server.yaml` 传给相应命令。相对路径以运行命令的当前目录为基准。

## 2. 下载哪些数据，如何预处理

| `--dataset` | 必要原始文件 | 模型输入 | 默认 OSM 网格 |
|---|---|---|---|
| `kitti` | Raw synced+rectified 的 `image_02`、OXTS、三份标定和时间戳 | 单前视图 | 前方50m、左右各25m，100×100 |
| `boreas` | `camera/`、`calib/P_camera.txt`、`T_camera_lidar.txt`、`T_applanix_lidar.txt`、`camera_poses.csv`、本序列及参考序列 GPS CSV | 单前视图 | 前方50m、左右各25m，100×100 |
| `nuscenes` | 六路 camera samples、对应版本 JSON metadata | 同一 sample 的六相机环视 | 自车四周各50m，200×200 |

统一 **0.5m/格、前方朝上**，六层为道路、人行横道、人行道、建筑、植被/地形、停车场；六个独立二值层允许重叠。不要把原始 OSM 配成六选一类别图。

下载入口、**完整目录树、GPS/标定参数、坐标方向、OSM 来源与配准说明**见 [数据预处理说明](docs/datasets.md)。首次使用请先按其中目录放置数据，再执行下面对应命令。

**原始数据下载好后，一条命令完成：检查标定 → 自动确定地图范围 → 下载并缓存OSM → 原生六层渲染 → 结构标签 → 完整审计。无需打开OSM网站、手动框区域或准备XML。** 渲染所需的两份固定版本源码缺失时也会自动下载；预处理不下载模型权重。三种数据集各一真实样本已跑通，并验证离线复用，见[一键流程实测](docs/automatic-osm-validation.md)。

下面只需要替换原始数据目录和输出目录。KITTI/Boreas未提供划分文件时，自动发现含图片的序列并全部作为train；**不会凭相邻帧随机生成“测试集”**。nuScenes默认使用官方划分。

```bash
python -m bev_osm preprocess --dataset kitti --raw-root /data/kitti --out data/prepared/kitti

python -m bev_osm preprocess --dataset boreas --raw-root /data/boreas --out data/prepared/boreas

python -m bev_osm preprocess --dataset nuscenes --raw-root /data/nuscenes --version v1.0-trainval --out data/prepared/nuscenes
```

- 不传 `--osm`，按轨迹涉及的空间块串行下载OSM，检查道路节点及建筑关系完整性、实际渲染区域覆盖，保存来源时间与SHA256。默认共享缓存为输出父目录的 `.osm-cache/`，可用 `--osm-cache /data/osm-cache` 指定。重复运行同一命令会校验并复用已完成结果；中断重跑复用有效地图缓存。
- 正式训练/验证/测试划分：追加 `--splits splits.json`；示例在 `configs/splits/*.example.json`。示例只说明格式，不保证地理隔离。应按不重叠路段/区域划分。
- 下载完成后可加 `--offline` 完全使用本地源码/地图缓存。缓存缺失会明确报错，不生成空白标签。预处理参数或原始数据改变时须使用新的 `--out`，不会覆盖另一份实验。
- 已有区域XML也可用 `--osm /data/osm/region.osm`。多城市/大数据建议预备完整区域 XML。`--osm-map regions.json` 接受 `{ "boston-seaport": "/data/osm/boston.osm", "singapore-onenorth": "/data/osm/onenorth.osm" }` 这样的 location/region→路径字典。不能同时传 `--osm` 和 `--osm-map`。
- nuScenes mini 使用 `--version v1.0-mini`。mini/trainval 的官方划分只有 train/val；独立 test 需下载 v1.0-test 再预处理。**验证集不冒充封存测试集。** 自定义划分同样可传 JSON。
- `--frame-stride 5` 每序列每5帧取1帧。`--max-frames 1` 只作安装检查，会截断后续 split，不用于正式性能报告。
- 原始位姿仅用于离线摆放 GT。nuScenes 使用官方球面坐标桥接并检查实际格距，仍需核验 OSM 与影像的配准；六相机只用静态外参融合，没有使用真实位姿补偿相机时差。
- 标签由原生 MIA 引擎一次生成六层、DiffMap 的源实例/方向、LDPoly 的轮廓顶点和星形路口标签。所有方法复用同一 `manifest.jsonl`，不各自偷偷生成不同 GT。

```bash
python -m bev_osm audit --data data/prepared/kitti
```

`audit` 会实际解码每张相机图片，核对内参/图片尺寸、刚体外参、相机数量、六层标签、支持域，以及记录的 manifest/目标文件哈希。它不能证明 OSM 与道路实测位置完全一致。

**Boreas 迁移提醒：** 旧版本的0倾角/单位外参 manifest 必须重新预处理；现要求上述两份静态外参文件，缺失时报错。文件名中的 lidar 只表示标定参考系，不读取点云。

预处理完成目录包含 `manifest.jsonl`、`targets/`、`metadata/`、`osm/`、`request.json`、`splits.resolved.json`、`audit.json`、`validation.json`、`complete.json`。图片引用原始文件的绝对地址；移动到另一台服务器应在新路径重新预处理，或系统性迁移 manifest 路径，不能照搬旧机器路径。OSM 版本、渲染源码和输入哈希被记录。地图与拍摄时间差、OSM 缺失和官方道路渲染宽度使其仍是**弱监督参考**。

## 3. 训练：只切换 method、dataset 和 data

```bash
python -m bev_osm train --method mia --dataset kitti \
  --data data/prepared/kitti --out runs/mia-kitti --device cuda

python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-kitti --device cuda

python -m bev_osm train --method ldpoly --dataset boreas \
  --data data/prepared/boreas --out runs/ldpoly-boreas --device cuda

python -m bev_osm train --method star --dataset nuscenes \
  --data data/prepared/nuscenes --out runs/star-nuscenes --device cuda
```

相同方法可换任一数据集。网格从预处理 manifest 读取，前视与环视自动适配，不需要改 Python。四种方法用同一测试划分比较时，将四条命令中的 `--dataset`/`--data` 设为一致。

配置分成 `configs/methods/*.yaml` 与 `configs/datasets/*.yaml`。可用 `--epochs`、`--batch-size`、`--lr` 覆盖训练预算；不会因此换成小网络。`--epochs`、`--batch-size` 会覆盖两阶段方法的每一阶段。DiffMap 未覆盖时遵循论文 VQ 阶段 batch=8；显式 `--batch-size 1` 则各阶段均为1。LDPoly 的 `lr` 默认是作者基础值，会乘图像 batch size；显式 CLI `--lr` 则为最终学习率，不再自动乘 batch，也不额外乘六类。

两阶段默认自动依次训练，也可以分开运行：

```bash
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-codec --stage codec --device cuda
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-generator --stage generator \
  --init runs/diffmap-codec/codec.pt --device cuda
```

星形对应 `structure` → `map`。跳过必需阶段会报错。LDPoly 直接使用完整预训练 KL-f8，不训练缩小版 VAE。DiffMap 的旧 compact checkpoint 与新完整框架不兼容。

续训使用原命令加 `--resume`，输出目录和所有配置保持不变。保存模型、优化器、调度器、随机状态和当前批次位置。当前严格续训还要求相同 manifest 哈希及资产绝对路径；跨服务器应先统一挂载路径，不能仅改路径后称为完全相同的续训。

产物：`last.pt`、各阶段 `.pt`、`config.json`、`provenance.json`、`progress.json`、`status.json`、`complete.json`。默认保存固定训练轮数的最终权重；不在测试集上挑 epoch/阈值。

仅检查软件链路可加 `--max-steps 1`。这会标记 `smoke_only`、**不会标记训练完成**。当前完整模型默认 FP32 单设备，无 DDP/AMP 显存收益保证：DiffMap 完整参考配置约11亿参数，LDPoly 主 U-Net 约2.96亿参数，训练还包括视觉模型、编码器、梯度与优化器状态。六视图激活更大；不能据此前小模型的笔记推断24GB显存可用。请先在服务器做真实一步显存检查，再决定 batch size。

## 4. 测试、预测、原版 MIA 对照

```bash
python -m bev_osm evaluate \
  --checkpoint runs/diffmap-kitti/last.pt --data data/prepared/kitti \
  --split test --out runs/test-diffmap-kitti --device cuda
```

nuScenes trainval/mini 的开发评估使用 `--split val`。`--limit N` 是明确标记的子集诊断，不称为完整测试。

所有方法保存六层概率 `predictions/*.npz`、指标 `evaluation.json`、RGB/GT/预测对照 `index.html` 与 PNG。绘图读取真实模型输出，不做形状美化；不确定的白色空白不强称为空地。指标包含每类全局 IoU，以及逐帧边界 F1、距离和道路 clDice；这些指标不等于已验证所有路口连接正确。

只预测、不读取 GT：

```bash
python -m bev_osm predict \
  --checkpoint runs/diffmap-kitti/last.pt --data data/prepared/kitti \
  --split test --out runs/predict-diffmap-kitti --device cuda
```

`predict` 只读取 manifest 的图片、静态标定、网格，不打开 `targets/` 或结构标签 sidecar；也可按 [输入协议](docs/input-contract.md) 创建无 GT 的 manifest。`evaluate` 读取 GT 用于输出后的评分，但 GT 不传入预测模块。完整检查点迁移后，可用 `--config server.yaml` 重定位外部源码/预训练资产。

原作者 MIA mapper 无本地训练对照：

```bash
python -m bev_osm export-mia --dataset kitti --out weights/mia-original-kitti.pt
python -m bev_osm evaluate --checkpoint weights/mia-original-kitti.pt \
  --data data/prepared/kitti --split test --out runs/test-mia-original --device cuda
```

`export-mia` 不做任何优化；导出的模型仍是作者预训练 mapper。`train --method mia` 则从同一预训练参数开始微调，两者命名区分。nuScenes 导出使用 `--dataset nuscenes`，加入的是本项目六视图静态融合适配。

## 5. 验证与代码位置

```bash
python -m unittest discover -s tests -v
```

完整源依赖已 setup 时检查原网络形状、采样公式、官方 MIA decoder 对齐、坐标与六视图融合、结构标签和 GT 输入隔离、断点恢复。未下载外部源码时，对应集成测试会明确 skip。

本轮核对了 KITTI 四序列132帧（131通过，1帧因时间差超限拒绝）、Boreas 200帧，以及官方 nuScenes mini 的真实六相机固定样本。三数据集均实际完成原生六层 OSM 预处理；nuScenes 的全元数据检查与一组真实六图检查分开报告。服务器 CUDA/完整大规模训练尚未实测。独立数值/接口测试不等同于训练精度。详细记录见 [验证范围](docs/validation.md) 和 [相机投影审计](docs/sensor-validation.md)。

```text
bev_osm/
  cli.py / engine.py       # 唯一公共命令、训练、续训、测试
  vision.py               # 完整 MIA 特征提取 + 单图/六视图适配
  methods/                # mia / diffmap / ldpoly / star
  datasets/               # 三数据集原始数据读取、几何、六层/结构监督
  manifest.py             # 统一数据协议；推理严格隔离 GT
  assets.py               # 固定版本源码/权重安装
configs/                  # 方法、数据集、服务器、split 示例
tests/                    # 可复现的软件与几何检查
docs/                     # 方法、数据、输入协议、验证说明
```

旧试验脚本、compact 模型、OrienterNet 对照和过时文档从主代码树移除。原始数据、权重、历史运行结果不纳入 Git；本机历史源码已另作归档。第三方来源和许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
