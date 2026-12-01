# 第三方来源与许可

外部完整源码通过 `setup` 下载到忽略的 `third_party/`，权重到 `weights/`。不将外部权重、图片或 OSM 提取打包上传。任务适配和算法边界见 `docs/methods.md`、`docs/mia-star.md`。

| 资源 | 固定版本/来源 | 许可与使用边界 |
|---|---|---|
| [MIA](https://github.com/MapItAnywhere/MapItAnywhere) | `6dbfaa569c7f384204a9c4c5b915414c1c87451f` | 根 LICENSE 为 CC BY-SA4.0；部分 OrienterNet 派生文件另有 CC-BY-NC 声明，保留各文件许可 |
| [MIA 权重](https://huggingface.co/mapitanywhere/mapper) | mapper-excl-ood，SHA256 `51a063fa03c24984bcf4bbd15d64011d83f72af209727bc6a5c3caee5aea2735` | 遵循作者权重发布条款 |
| [LDPoly](https://github.com/HeinzJiao/LDPoly) | `6f9d3419755704c12ee7de0f2c024cb083dd23f7` | 作者 LICENSE.md 为 CC BY-NC-SA4.0；完整源码与 LDM 派生组件按原文件许可保留，不重新标为 MIT |
| [KL-f8](https://ommer-lab.com/files/latent-diffusion/kl-f8.zip) | SHA256 `c9890a9697c53045ad52965b33aadc3429d43a644c9af4c01ede3d551f3adf0a` | CompVis latent-diffusion 发布的权重；不得据本仓库公开而推断额外授权 |
| [MapMachine 的 MIA 分支](https://github.com/tonyzzzzzz/map-machine) | `2f072bba7acd6f75d7a51107fd82ba9f85cba3fc` | 代码 MIT；图标另有 CC-BY4.0 条款，保留原声明 |
| [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) | pip `nuscenes-devkit==1.2.0` | 使用其官方 scene split；数据仍适用 nuScenes 数据许可 |

DiffMap 是依据[原论文](https://arxiv.org/abs/2405.02008)独立实现的完整机制，未声称获得作者未发布的训练实现和确切网络宽度。完整 LDM 组件通过上述固定 LDPoly 源码调用。[HDMapNet](https://github.com/Tsinghua-MARS-Lab/HDMapNet) 是地图解码/监督结构及环视学习式视角变换、max融合的参考，原仓库 GPL-3.0；本项目用 torchvision 标准 ResNet18 等组件独立表达相应结构，不拷贝其源文件。torchvision、PyTorch、DINOv2 及其他组件继续适用各自许可。

原生渲染提取 MIA 中 `COLORS`、`checkColor`、`draw_bev` 三个定义，保持原函数不改写；外层负责坐标采样、来源记录、完整性检查。MIA 网络调用绕过不相关的训练框架注册，单前视未替换其骨干、投影或 decoder；环视按用户任务替换投影/融合，保留其DINO编码器，详见 `docs/surround.md`。

OSM 标签源于 **© OpenStreetMap contributors**，遵循 [ODbL](https://www.openstreetmap.org/copyright)。原始 KITTI、Boreas、nuScenes 图片与位姿分别遵循各数据集条款；本仓库不再分发它们。渲染数据的发布仍需保留来源说明。

此整理没有为仓库所有者选择新的整体开源许可证。各第三方许可原文随固定来源保留，本文件不替代其许可条款。
