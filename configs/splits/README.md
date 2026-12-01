# 可执行数据划分与来源

默认不再根据本机已下载的数据把所有序列当训练集，也不随机拆相邻视频帧。每套划分包含可编辑的 `train.txt`、`val.txt`、`test.txt`、`sources.json` 与说明。不存在的官方角色用注释空文件表示，不重复使用同一批图像伪造第三组。

| 数据集 / 预设 | train | val | test | 性质 |
|---|---:|---:|---:|---|
| KITTI Raw / `monolayout_author`（默认） | 30 序列，15,167 帧 | 8 序列，2,063 帧 | 无 | 精确保留 MonoLayout 作者当前发布的 Raw 文件名单；与论文正文数量不同 |
| Boreas / `public_pose_23_4_4`（默认） | 23 序列 | 4 序列 | 4 序列 | 本项目适配；只用官方训练池中公开位姿的31段记录 |
| Boreas / `official_odometry` | 31 序列 | 无 | 13 序列 | 官方里程计序列名单；test GT 位姿未公开，不能直接视为可构建OSM GT的完整协议 |
| Boreas / `official_localization` | 28 序列 | 无 | 10 序列 | 官方定位序列划分，借用于 OSM 任务 |
| nuScenes trainval / `mia_roddick`（默认） | 698 场景 | 148 场景 | 无 | MIA 作者代码中的 Roddick 划分 |
| nuScenes / `official` | 700 场景 | 150 场景 | 150 场景 | SDK 官方名单；trainval/test 随数据版本选择 |
| nuScenes mini / `official_mini`（mini 默认） | 8 场景 | 2 场景 | 无 | 官方调试子集，不是完整性能基准 |

## TXT 格式

每行一个完整序列，或者一个闭区间。支持空行及 `#` 注释，例如：

```text
2011_09_26_drive_0005_sync 0 153
2011_09_26_drive_0039_sync
```

KITTI 范围是 `image_02/data` 的原始整数帧号；Boreas 范围是相机文件名中的整数微秒时间戳。范围必须在抽帧和 `max_frames` 截断之前应用。nuScenes 使用完整 `scene-NNNN`，不把不透明 sample token 当整数帧号。重复或重叠范围、同一序列进入不同角色都会报错。

可复制一套目录再编辑 TXT 扩展实验。`sources.json` 记录原始代码链接、固定提交、原始文件 SHA256、导出 TXT 的 SHA256。加载时同时记录当前 TXT 哈希；修改后标记 `modified_from_export=true`，不再称为未经修改的作者划分。新加入序列必须明确放进一个角色；本地缺少官方成员应显式报告，不能悄悄改成另一套基准。

## MIA 具体做了什么

[MIA 论文 §5、附录 A.2](https://arxiv.org/html/2407.08726v2#S5) 对自己的 Mapillary 数据采用每城市 80%/10%/10% 的地理分区。MIA-ID 包含纽约、洛杉矶、旧金山、芝加哥；Houston、Pittsburgh 是 MIA-OOD，另有农村和非美国城市测试。原始 Mapillary 样本对应的数据集 `split.json` 才是其精确样本名单，不能拿这些城市比例编造 KITTI/Boreas 序列号。

MIA 在外部数据上使用 **nuScenes 的 Roddick 划分**和 **KITTI-360-BEV 的 Gosala/SkyEye 划分**。它不是 KITTI Raw。这里的 `mia_roddick` 从[作者代码](https://github.com/MapItAnywhere/MapItAnywhere/blob/6dbfaa569c7f384204a9c4c5b915414c1c87451f/mapper/data/nuscenes/splits_roddick.py)导出：698/148，另 50 个 calibration 场景属于训练集，不能当独立测试。作者 loader 的 test 路径也映射到 val；本项目保持名称 val，避免把验证集包装成封闭测试集。

## 是否都要求地理不重叠

不是统一规则，取决于研究问题。MIA 明确关注地理泛化，其城市内划分与 Roddick 协议以空间分离为目标。nuScenes 的[官方 SDK](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/utils/splits.py)提供场景名单；**不同场景 ID 本身不证明地图范围没有重叠**。Boreas 是多季节重复路线数据，[官方划分](https://github.com/utiasASRL/pyboreas/blob/8e100ff82ecd4992511da61b016398dbd230f205/pyboreas/data/splits.py)适合评估不同时间/天气记录，不能据此声称未知地理区域泛化。

KITTI Raw 这里采用[MonoLayout 作者公开 Raw 文件](https://github.com/manila95/monolayout/tree/7ddd2064597c8c7b27a9ed79c14192ad17e88d69/splits/raw)，它在 README 说明沿用 Schulter 等人的训练/评估序列。实际发布数量与论文不同，已在预设内记录。序列互斥不等于道路地理互斥。

Boreas [官方 README](https://github.com/utiasASRL/pyboreas/blob/8e100ff82ecd4992511da61b016398dbd230f205/README.md)说明 test 的 GT 位姿未公开。OSM 标签构建需要真实可用的位姿，因此默认从官方31段训练记录中固定选取23/4/4，用不同日期覆盖季节；完整名单及选择依据已记录。它明确是本项目的相机到OSM适配，不称为作者标准，也不声称地理留出。原始官方名单仍完整保留供参考。

若额外研究“未见过的道路区域”，应另建明确命名的空间留出协议，依据真实相机轨迹和地图覆盖范围进行检查，并留出空间缓冲。它是更严格的**额外实验**，不应覆盖原作者名单或把所有论文默认协议都说成地理完全不重叠。六层原生 OSM 标签、相机设置和指标已改变，因此即使沿用序列划分，也不代表复现了上述论文的全部基准结果。
