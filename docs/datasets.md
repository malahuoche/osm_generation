# 原始数据 → 六层 OSM 训练数据

完成依赖安装、把原始数据按下文目录放好后，OSM无需手工下载。最短命令是 `python -m bev_osm preprocess --dataset kitti --raw-root /data/kitti --out data/prepared/kitti`；Boreas将dataset与root改为boreas，nuScenes再指定 `--version v1.0-trainval`。

四种方法共用同一条数据管线：**原始 RGB、静态相机标定 → 模型输入；数据集位姿、OSM 矢量 → 离线生成监督标签**。推理不读取 OSM、GPS 或全局位姿，也不读取 LiDAR/radar 测量。nuScenes 的发布位姿本身来自数据集定位系统；使用这些位姿摆放 GT 不等于把传感器测量送入模型。

先安装项目依赖并执行：

```bash
python -m bev_osm setup --method all
```

Linux 原生地图渲染依赖 Cairo，通常需要系统包 `libcairo2-dev`、`pkg-config`、`python3-dev`。官方 MIA / MapMachine 源码由 setup 固定版本；渲染时调用 MIA 原函数和原样式。不要用地图截图或 nuScenes 原生 HD map 替代这里的 OSM 标签。

## 坐标、类别与文件约定

| 输入 | 输出格网 | 地图原点 | 坐标 |
|---|---|---|---|
| KITTI / Boreas 单前视图 | 100×100，0.5m/格 | 相机水平位置，画面下方中心 | 右为 +x，前为 +y；左/右约25m，前方50m |
| nuScenes 六相机 | 200×200，0.5m/格 | 自车中心 | 右为 +x，前为 +y；四周各约50m |

格点严格使用 MIA 的 `x=(col-origin_col)×resolution`、`y=(origin_row-row)×resolution`。前视首格 `(-25,50)`、末格 `(24.5,0.5)`；不是再加半格的另一套网格。nuScenes 官方自车坐标为 x前/y左/z上，地图坐标转换为 x右=-ego_y、y前=ego_x。

六层顺序固定为 `road, crossing, sidewalk, building, terrain, parking`，对应 MIA 原生九层中的 `[0,1,2,4,6,7]`。标签为六个二值通道，可有重叠，**不是一个互斥类别编号图**。白色仅表示六层未标注，不证明物理上是空地。道路宽度沿用官方渲染规则，不是相机测量出来的宽度。

输出目录：

```text
prepared/
  manifest.jsonl             # 图像、静态标定、split、grid、target相对路径
  targets/0000000.npz        # target[6,H,W]、support[1,H,W]和结构标签
  metadata/0000000.json      # 离线地理变换、源OSM IDs、渲染/数据哈希
  osm/                      # 自动下载时保留的矢量快照及来源
  audit.json                # 类别计数、split计数、源代码哈希、缺失/歧义计数
  complete.json             # 完成标记和manifest/audit哈希
```

`support` 是静态标定下相机水平视野及本地 MIA 50m 范围的覆盖，**不是遮挡感知的“确实看见”标记**。训练/评估还与实际 MIA 特征有效区取交集。完整六层 GT 先生成，再使用 support 限制监督；不把三角形视野裁切边缘当成建筑轮廓。新manifest记录target NPZ与结构metadata JSON的SHA256，`audit`会校验；旧manifest缺少结构哈希时报告缺失数量。

## KITTI

使用 [KITTI Raw 官方页面](https://www.cvlibs.net/datasets/kitti/raw_data.php) 的 **synced+rectified** 数据，必须保留原始目录和帧号：

```text
/data/kitti/
  2011_09_26/
    calib_cam_to_cam.txt
    calib_imu_to_velo.txt
    calib_velo_to_cam.txt
    2011_09_26_drive_0005_sync/
      image_02/data/0000000000.png
      image_02/timestamps.txt
      oxts/data/0000000000.txt
      oxts/timestamps.txt
```

这里只用左彩色相机 `image_02`。标定文件名中出现 velo 是坐标变换链需要矩阵，不需要 `.bin` 点云。内参使用 `P_rect_02`，包含 rectification 和相机基线，保留 `solve(K,P[:,3])` 的全部平移项。OXTS 的经纬度为度，姿态为弧度；仅用于标签的相机位置、水平前向。输入图像校正只用固定安装倾角，不使用逐帧 OXTS 重力。上坡/车体动态俯仰仍可能引入误差，这需要模型或独立视觉重力估计解决。

准备 `splits-kitti.json`：

```json
{
  "train": ["2011_09_26_drive_0005_sync"],
  "val": ["2011_09_26_drive_0013_sync"],
  "test": ["2011_09_26_drive_0018_sync"],
  "regions": {
    "2011_09_26_drive_0005_sync": "kitti-0005",
    "2011_09_26_drive_0013_sync": "kitti-0013",
    "2011_09_26_drive_0018_sync": "kitti-0018"
  }
}
```

这些序列名只是格式示例，**不保证它们地理上不重叠**。正式泛化评估应检查路线交叠并按地点分组，不应随机拆相邻帧。一个序列不能同时出现在多个 split。

```bash
python -m bev_osm preprocess --dataset kitti \
  --raw-root /data/kitti --out data/prepared/kitti \
  --splits splits-kitti.json --osm /data/osm/karlsruhe.osm
```

只做端到端安装检查时，可加 `--max-frames 1`。它按固定排序截取样本，会使其他 split 暂时为空，因此不是可用于评价泛化的小数据集构造策略。`--frame-stride 5` 在每条序列内每5张取1张，但仍按序列划分 split。

原始 KITTI 下载若包含了所有传感器，可以保留；本管线不会读取它们。图像尺寸、30字段 OXTS、时间戳对应均校验，RGB/OXTS 超过50ms不匹配会报错。K 转到 MIA Camera 字典时主点加0.5，恰好抵消官方 Camera 的 COLMAP 半像素换算，不进行第二次补偿。

## Boreas

遵循 [pyboreas 官方数据说明](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md)：

```text
/data/boreas/
  boreas-2020-11-26-13-58/
    camera/<整数微秒时间戳>.png
    calib/P_camera.txt
    calib/T_camera_lidar.txt
    calib/T_applanix_lidar.txt
    applanix/camera_poses.csv
    applanix/gps_post_process.csv
  boreas-其他序列/
    camera/...
    calib/P_camera.txt
    calib/T_camera_lidar.txt
    calib/T_applanix_lidar.txt
    applanix/camera_poses.csv
    applanix/gps_post_process.csv
```

图片已 rectified。`P_camera.txt` 读取发布内参，不重复去畸变。`camera_poses.csv` 的相机时间戳与图片文件名精确对应；GPS 文件时间为秒，经纬度为弧度。GPS 必须在相机曝光时间两侧都有记录，间隔不超过20ms。

所有 Boreas 轨迹使用共享 ENU，因此还需要参考序列 `boreas-2020-11-26-13-58` 的 GPS 文件首行确定坐标方向。不能把 easting/northing 当成 UTM，也不能把每一条序列的第一帧当成新的地理原点。旋转遵循 [官方 pyboreas 工具代码](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/utils/utils.py) 的 passive Euler 约定。

```bash
python -m bev_osm preprocess --dataset boreas \
  --raw-root /data/boreas --out data/prepared/boreas \
  --splits splits-boreas.json --osm /data/osm/boreas-area.osm \
  --reference-gps /data/boreas/boreas-2020-11-26-13-58/applanix/gps_post_process.csv
```

`splits-boreas.json` 与 KITTI 格式相同，scene_id 换成 Boreas 目录名。GPS 不在默认位置时，`--gps-files` 可传 JSON 路径，内容为 `{ "boreas-序列名": "/path/to/gps_post_process.csv" }`。默认参考 GPS 路径就是上例，无需重复下载参考序列图片。

只需要补下载元数据时，可按官方公开 S3 方法取单文件，例如：

```bash
aws s3 cp s3://boreas/boreas-2020-11-26-13-58/applanix/gps_post_process.csv \
  /data/boreas/boreas-2020-11-26-13-58/applanix/gps_post_process.csv --no-sign-request
aws s3 cp s3://boreas/boreas-2020-11-26-13-58/calib/ \
  /data/boreas/boreas-2020-11-26-13-58/calib/ --recursive --no-sign-request
```

相机静态安装方向由 `T_applanix_lidar @ inverse(T_camera_lidar)` 求得，再将官方Applanix的right/forward/up轴转换为统一forward/left/up；从真实静态旋转计算MIA图像校正倾角。两份外参都必须有，缺少时直接报错，不用单位外参或0倾角占位。文件名的lidar仅表示标定参考坐标系，模型不读取点云。逐帧轨迹姿态只用于GT；地图绝对高度仍采用0参考基准，并非测得海拔。

**旧Boreas prepared目录需要重新预处理**，才能替换旧版本记录的0倾角/单位外参。仅更新训练代码不会自动修改旧manifest。详细标定链与200帧核查见[相机投影审计](sensor-validation.md)。

## nuScenes 六相机

从 [nuScenes 官方下载入口](https://www.nuscenes.org/nuscenes#download) 取得对应版本的 camera samples 与 metadata。[官方教程](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/tutorials/nuscenes_tutorial.ipynb) 还给出可公开读取的 [mini 归档](https://www.nuscenes.org/data/v1.0-mini.tgz)。归档包含多种传感器，不等于本任务需要它们；预处理只读下面文件，无需 LiDAR/radar samples、sweeps、3D检测框或原生地图掩码：

```text
/data/nuscenes/
  samples/CAM_FRONT/*.jpg
  samples/CAM_FRONT_RIGHT/*.jpg
  samples/CAM_BACK_RIGHT/*.jpg
  samples/CAM_BACK/*.jpg
  samples/CAM_BACK_LEFT/*.jpg
  samples/CAM_FRONT_LEFT/*.jpg
  v1.0-mini/                 # 或 v1.0-trainval / v1.0-test
    sample.json
    sample_data.json
    scene.json
    log.json
    sensor.json
    calibrated_sensor.json
    ego_pose.json
```

官方表定义见 [nuScenes schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)。按 sample 的六个 `is_key_frame` camera records 组样本，缺任一相机或重复相机即报错。四元数按官方 `w,x,y,z`，外参是 camera→ego；图片内参来自 calibrated_sensor，尺寸与 sample_data 检查一致。JSON 重复token、断开的表引用、错误相机目录、未知version均拒绝。

每个相机的链条是 `sample → sample_data → calibrated_sensor → sensor`，其曝光位姿另外通过 `sample_data.ego_pose_token → ego_pose` 获得。camera与其ego_pose时间戳必须精确一致；相机keyframe与sample的时间偏差超过100ms会报错，这个守卫阈值不是同步精度承诺。nuScenes microsecond时间戳按整数处理，不从JPEG文件名猜测配对。

输入仅使用静态 calibrated_sensor 外参。每个视角先得到原生 MIA 相机局部 BEV，再映射到统一 ego 网格。静态安装倾角用于MIA重力校正，水平光轴决定相机局部BEV的旋转，水平杆臂决定平移。**不使用全局 ego_pose 对六相机曝光时差做补偿**；最大相机时间差及由发布位姿计算的移动量写入离线audit，不送入模型。GT 使用 CAM_FRONT 曝光时刻的发布 ego_pose 摆放原点和朝向。数据集位姿定位来源与模型输入应分开说明。

```bash
python -m bev_osm preprocess --dataset nuscenes \
  --raw-root /data/nuscenes --out data/prepared/nuscenes-mini \
  --version v1.0-mini --splits official
```

`--splits official` 使用官方 devkit 场景列表，需要安装 `nuscenes-devkit`。mini 只有 mini_train / mini_val，**没有独立 test**；检查只能写 `evaluate --split val`，不能把它称为封存测试。完整 trainval 同样有 train/val；真正 test 需要另行准备 v1.0-test。官方场景划分并不保证城市/地理位置不重叠。

nuScenes→OSM 地理配准不是下载原生 HD map 就自动解决的问题。默认 `--georef-mode official_spherical` 使用 [官方 export_poses.py 的 derive_latlon](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/scripts/export_poses.py)：距离为 `hypot(x,y)` 米、方位由 x/y 决定、球半径6378137m。实现用数学等价的球面 AEQD 正逆投影，并处理零坐标及全部象限；不是把米坐标直接加到 Web Mercator 投影坐标。官方维护者在 [issue960](https://github.com/nutonomy/nuscenes-devkit/issues/960) 推荐了这条转换路线。

这是上游球面近似，不能称为 WGS84 椭球下精确测绘。与 WGS84 测地距离比较，Boston/新加坡格距误差小于约0.7%，每帧 `geodesic_cell_size_m` 记录实际值；任何配置导致格距偏离名义值超过2%会停止，防止0.37m格距被标成0.5m。真实scene-0061样本两轴为0.499602/0.497056m，这个差异在native渲染之前已存在，来自官方球面桥接与椭球的差异，**不是MapMachine像素量化**。它不影响局部相机坐标/像素投影与SDK一致性的核验，但影响OSM地理配准，50m尺度可能累积约0.3m。四个原点来自官方脚本；[开发者说明](https://github.com/nutonomy/nuscenes-devkit/issues/144) 仍明确地图与GPS不保证完美配准，不能据此宣称测绘级GT。

已测量地区配准参数可通过 `--georef-mode corrected --georef-file /data/osm/georef.json` 传入；JSON 为每个 location 的 `map_to_epsg3857` 2×3矩阵，将 nuScenes 全局地图 XY 转为 EPSG:3857 XY。这个矩阵可以包含尺度、旋转、平移；应在训练前用独立地理控制点确定，不应从测试图像与预测挑选最优偏移。未做真实地图对齐检查的 nuScenes 产物不能用于宣称几何精度。

## 自动下载OSM与一键预处理

默认省略 `--osm`：程序从所选图片的离线轨迹及标定计算地图覆盖范围，包含实际渲染边距。先检查Cairo/PROJ和两份固定版本渲染源码，再向Overpass只读服务下载轨迹所需的空间块，复用相邻帧相同块；不把跨城市轨迹包成巨大的矩形，也不逐帧重复请求。

```bash
python -m bev_osm preprocess --dataset kitti \
  --raw-root /data/kitti --out data/prepared/kitti \
  --osm-cache /data/osm-cache
```

第一次联网，之后相同输入/参数重复运行会校验已完成数据并直接返回。下载或渲染中断后重新运行同一命令即可：已验证地图块保留，未完成的渲染重新执行。`--offline` 禁止任何下载，要求本地渲染源码和所需地图缓存完整。原数据、参数或预处理代码变化时要求新的输出目录，保护旧实验；不同输出目录仍可共享OSM缓存。

KITTI/Boreas不传 `--splits` 时，只发现实际含前视PNG的序列，全部分到train；Boreas仅含参考GPS的目录不会被当作训练序列。解析结果写入 `splits.resolved.json`。要评估泛化，必须另给明确的独立scene/region划分JSON。nuScenes省略该参数时保留官方划分，不重分配相邻帧。

下载器使用串行请求、有限重试和原子文件写入，尊重429/Retry-After；长时间限流会提示稍后重跑，不轮换主机绕过限制。XML错误/截断、缺节点、缺关系成员、冲突版本和损坏缓存不能产生完成标记。缓存只在查询、端点和文件校验一致时复用；不会在重新训练时静默换成另一版当前OSM。要使用新快照，指定新的缓存目录及新的输出目录。

**范围与对象完整性分别检查。** 下载来源sidecar的哈希须与XML一致；逐个way节点和递归关系成员必须完整。多块合并记录真正的查询区域并集，核验每帧完整render bbox被覆盖，不把包围所有块的大矩形伪称为完整查询区域。不根据返回节点的包围盒推断覆盖。局部查询仍可能漏掉边界全在查询区域外的大型包围面；完整引用不是独立测绘真值。

OSM和来源记录写入 `OUT/osm/`，共享缓存默认 `OUT.parent/.osm-cache/`。记录每块查询范围、来源时间、OSM数据库时间、SHA256，以及 `© OpenStreetMap contributors / ODbL`；不同块不是同一时刻的历史快照。当前OSM与KITTI/Boreas/nuScenes拍摄年份不同，仍可能有新增/拆除建筑、缺失标签和样式道路宽度差异。

高级选项：

- `--osm file.osm`：使用已有完整XML。
- `--osm-map regions.json`：使用 `{region_or_location: XML路径}` 映射；`.osm.pbf` 应先用osmium等工具导出XML。
- `--osm-endpoint URL`：自建/指定Overpass。大范围训练优先区域导出或自建实例；公共服务每次运行最多有限地图块，超限会给出使用区域提取的提示。
- `--osm-provider osm-api`：仅小区域显式使用OSM编辑API的map/full读取，不是默认下载源或Overpass失败后的自动备用源。

下载设计依据：[Overpass官方POST用法](https://wiki.openstreetmap.org/wiki/Overpass_API#Quick_Start_(60_seconds):_for_Developers/Programmers)、[递归成员语义](https://wiki.openstreetmap.org/wiki/Overpass_API/Overpass_QL#Recurse_down_relations_.28.3E.3E.29)、[公共实例使用与限流](https://dev.overpass-api.de/overpass-doc/en/preface/commons.html)、[OSMF API用途说明](https://operations.osmfoundation.org/policies/api/)。

## 结构监督如何产生

- **DiffMap**：native Constructor 实际使用的 building way/relation 与 road way ID；逐对象用原绘制方法生成掩码，再在同一格点采样。多个实例重叠、GT阳性却找不到唯一来源的像素标为 invalid，不强配实例ID。建筑内孔保留；building:part-only 元素可能不被原生 FLAT 样式识别。道路方向来自原生道路 placement 后的源向量切线，正反两个36-bin标签，0为背景；它不是车道行驶方向。方向重叠/多切线冲突会屏蔽。
- **LDPoly**：从完整六层 GT 的各层轮廓生成 polygon-approximation 顶点，`approxPolyDP epsilon=1px`。这是 OSM 栅格任务的标签适配，不能称为直接拿到了作者原数据顶点。高斯默认 sigma=5px，即本格网2.5m，`--vertex-sigma-m` 可改。先提完整轮廓，再限制监督区；格网裁切边缘不作为真实角点。
- **Star**：道路源中心线图中真正共享的 OSM node，图度数至少3才成为接入点。16方向槽，向量分量为 `(row-down, col-right)` 米，沿源道路最多追踪4m。桥下/桥上仅坐标重合但没有共享节点不会被强接；同槽多分支作歧义屏蔽。不能从预测图 skeleton 捏造 GT。实际 junction 数超过 query capacity 时显式失败，增加 `--max-stars` 和模型容量，而不是静默截断。

## 训练、测试与本轮验证范围

```bash
python -m bev_osm train --method mia --dataset kitti \
  --data data/prepared/kitti --out runs/mia-kitti --device cuda
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-kitti --stage all --device cuda
python -m bev_osm evaluate --checkpoint runs/diffmap-kitti/last.pt \
  --data data/prepared/kitti --out runs/eval-diffmap-kitti --split test --device cuda
```

四种方法共享同一 manifest、样本顺序、六层GT。验证集用于调参，测试集不用于选择 epoch/阈值。准备阶段允许只有 train 的单帧安装检查；正式训练和评价会检查所需 split 是否非空。

本地已用真实 KITTI Raw `2011_09_26_drive_0005_sync/0000000000` 和真实 Boreas `boreas-2020-11-26-13-58/1606417097547313` 跑通“原始文件→几何→native6→结构监督→manifest”完整链路。两次只处理一帧，没有训练模型，不代表大数据质量或算法性能已验证。KITTI 检出14个道路来源、8个建筑来源、3个源节点路口；Boreas 为2、2、1。原生 OSM 某些语义层为空仍保留六通道，不改成两层展示。

独立测试覆盖：坐标尺度/方向、半像素约定、地理往返、官方球面公式与四象限、四元数、静态六相机组合、GT位姿不进入views、split重叠拒绝、OSM不完整拒绝、实例歧义、方向标签、非FOV伪顶点及源节点路口。运行：

```bash
python -m unittest discover -s tests -p 'test_datasets.py' -v
```

nuScenes 现已追加真实官方 mini 验证：固定 `scene-0061/ca9a282c9e77460f8360f564131a8af5`，原始6张JPEG、13个JSON表和官方SDK初始化需要的4张小地图。流式读取官方归档570,163,200字节后停止；归档经过的404个LiDAR成员被跳过，**没有点云文件落盘或参与预处理/模型**。SDK地图仅用于独立核对，不作为本任务GT。

专属15项检查全部通过，其中6项直接对照未修改的 `nuscenes-devkit==1.2.0`：外参最大差3.33e-16，全球→相机点坐标差2.4e-13m，像素投影差3.3e-10px；六相机BEV逆向采样也通过独立解析坐标检查。真实六路MIA视觉链运行得到有限的 `[1,128,200,200]` 特征，RGB-only输入字典只有 `id/views/grid`。该帧六相机实际曝光差42.579ms，对应发布位姿约0.323m移动；这部分未运动补偿，不能称为完全同步融合。

原生六层GT和真实MIA覆盖已生成，但本次没有训练模型或评价生成精度。仅一个真实场景跑通，不能替代对全部场景、路线、天气和OSM配准的检查。独立测试和详细记录见 [nuScenes 验证记录](nuscenes-official-validation-20261201.md)。复查命令：

```bash
NUSCENES_TEST_ROOT=/data/nuscenes-mini \
  python -m unittest discover -s tests -p 'test_nuscenes_official.py' -v
```

没有真实mini文件或官方SDK时，真实数据对照会明确显示skip，而不是假装用fixture完成实测。服务器CUDA、大规模训练、全部道路/建筑类型仍不在本次验证结论范围内。
