# nuScenes 官方数据与投影验证，2026-12-01

固定检查官方 mini 的 `scene-0061` 首个样本 `ca9a282c9e77460f8360f564131a8af5`。已跑通原始六相机文件读取、坐标链、官方SDK对照、原生六层OSM渲染和实际MIA六视角BEV提取。本记录验证数据/几何实现，**没有训练新模型，不是生成质量实验**。

## 数据来源与范围

- 官方来源：[nuScenes教程](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/tutorials/nuscenes_tutorial.ipynb) 中的 [v1.0-mini.tgz](https://www.nuscenes.org/data/v1.0-mini.tgz)。响应总长4,167,696,325bytes，ETag `0e429041111a03d43ec0419e1eb02d5f-497`。
- 从归档前部取得全部原始JSON，再流式遍历到固定样本6张相机图像，读取570,163,200压缩字节后停止。保存6JPEG、13JSON和SDK构造函数必需的4张小map。流中经过404个LiDAR成员，但未保存为文件、未解析其测量、未送入模型。不能把“未使用点云”写成“网络流完全不含点云字节”。
- 保留文件逐一记录SHA256；整个gzip提前停止，未验证完整4GB归档末尾CRC。下载快照用官方HTTPS及ETag固定，不能把逐文件本地哈希声称为官方提供的文件校验和。
- 官方SDK为 `nuscenes-devkit==1.2.0`，独立环境、原函数不改。验证保存 `nuscenes.py`、`geometry_utils.py`、`export_poses.py` 和本项目相关源文件哈希。
- 本任务GT是另行下载的当前OSM XML，经原始MIA/MapMachine样式渲染；nuScenes原生map只用于SDK初始化，不代替六层OSM标签。

## 独立对照结果

| 检查 | 结果 |
|---|---:|
| JSON表真实读取 | 404 samples、31,206 sample_data、31,206 ego_pose |
| 全部mini camera keyframe | 2,424条，曝光时间戳与所链接ego_pose完全一致 |
| camera keyframe相对sample时间 | -48,349至+1,204µs |
| 六相机静态外参与SDK transform_matrix最大差 | 3.33e-16 |
| 全球坐标→相机坐标，与SDK实际box变换最大差 | 2.38e-13m |
| 针孔投影，与SDK view_points最大像素差 | 3.28e-10px |
| 相机内参与SDK | 一致，MIA半像素转换只执行一次 |
| 六相机BEV warp与独立解析坐标 | 通过，米制位置与轴向保持 |
| 专属测试 | 15项通过，含6项真实数据/官方SDK对照 |
| 真实MIA六视角前向 | `[1,128,200,200]`，所有数值有限 |
| MIA实际覆盖 | 32,964 / 40,000格 |
| CPU两线程六视角前向时间 | 8.34s，仅本机单次记录 |

坐标测试采用同一真实全局标注点，分别经过本实现矩阵链与SDK `get_sample_data` 的Box变换，再独立投影。没有只把同一函数的输出与自身比较。SDK中的3D标注仅用于离线数学核验，不进入视觉模型。

实际MIA严格载入官方checkpoint `51a063fa03c24984bcf4bbd15d64011d83f72af209727bc6a5c3caee5aea2735`，source commit `6dbfaa569c7f384204a9c4c5b915414c1c87451f`。原单相机视觉结构保留；六视角通过静态外参转入ego格网，是本任务明确的融合适配。模型输入字典只有 `id/views/grid`，没有GT栅格、全局位姿或源OSM。

## 三类误差仍需区分

**相机/时间关系正确，不等于瞬时同步。** 此样本六路曝光跨度42.579ms，发布位姿的最大位移0.323040m，最大yaw变化0.003672°。当前只用静态标定融合，不用GT ego_pose做运动补偿。因此动态运动、车身俯仰、遮挡仍可能使融合边界错位。这是输入信息约束下的残差，不能用矩阵对照误差掩盖。

**官方地理桥接近似，不等于精确0.5m的地面格距。** [官方 export_poses](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/scripts/export_poses.py) 用半径6378137m的球面距离/方位公式；本实现的AEQD与其等价，并正确处理零坐标和象限。该帧旋转后的两轴WGS84测地格距为0.499602m、0.497056m。区别在渲染前就存在，来自球面与椭球半径，不来自MapMachine像素量化。50m内约可累积0.3m尺度误差。此桥接不参与相机针孔投影核验；它影响与外部OSM的地理配准。[官方开发者也不承诺地图/GPS完全对齐](https://github.com/nutonomy/nuscenes-devkit/issues/144)。

**正确读取OSM，不等于OSM覆盖真实世界全部结构。** 本样本六层阳性像素为 `[7394,0,3532,13435,0,0]`，依次为road、crossing、sidewalk、building、terrain、parking。空通道保留，没有改成两层。结构侧标签含6个道路来源、4个建筑来源、1个共享源节点路口；道路重叠和无法唯一归属像素被屏蔽。OSM与2018影像时间不一致、样式道路宽度和缺失标注都仍需检查。

## 复查

准备数据和源码安装见 [datasets.md](datasets.md)。测试命令：

```bash
NUSCENES_TEST_ROOT=/data/nuscenes-mini \
  python -m unittest discover -s tests -p 'test_nuscenes_official.py' -v
```

真实数据测试使用固定scene-0061首帧；需要对应六张JPEG、原始mini JSON表和SDK初始化的map文件。没有这些文件或SDK时，真实数据测试明确skip。一般预处理本身不需要SDK地图和3D标注。

本地实测结果位于 `data/nuscenes-official-audit/`：`index.html`/`overview.png` 展示原图、native6 GT和特征覆盖；`download-complete.json` 保存出处/逐文件哈希；`sdk-first-check.json` 保存逐相机SDK差异；`real-vision.json` 保存实际视觉前向；`validation-summary.json` 汇总源码哈希和结论；`prepared-native-final/` 是完成的统一manifest，包含目标文件与结构元数据哈希，已通过严格数据审计。

本次先在旧混合环境尝试视觉前向时遇到torch/torchvision版本不匹配，随后在全新独立安装环境运行成功；未通过更改官方投影代码来避开依赖问题。本轮没有证明所有nuScenes场景配准正确、没有验证大规模GPU训练，也没有用这个样本选择生成模型或指标阈值。
