# KITTI / Boreas 相机标定与投影核查（2026-12-01）

本页记录真实原始文件、独立公式对照和官方 MIA 投影检查。数值误差是**代码与参考变换的一致性**，不是道路/建筑实测几何误差，也不是模型预测精度。未使用任何 LiDAR / radar 测量。

## 本轮实际范围

| 数据 | 原始相机帧数 | 覆盖范围 | 结果 |
| --- | ---: | --- | --- |
| KITTI | 132 | `2011_09_26_drive_0005/0013/0018` 与 `2011_09_30_drive_0028` | 131帧通过；0028的第0帧时间差70.559ms，被50ms质量门限拒绝 |
| Boreas | 200 | `boreas-2020-11-26-13-58`，首尾相隔1035.41秒 | 200帧全部通过读取、时间覆盖、静态标定和官方姿态对照 |

Boreas 此前的本地 GPS 前缀只覆盖约57秒，不能支持全部200帧。本次从官方 S3 下载完整 `gps_post_process.csv`（77,647,402字节），验证完整时间范围。相机图片使用已有下载。测试生成的本地审计记录在 `data/sensor-projection-audit-20261201/`；该目录包含原始数据路径和下载文件，不进入代码仓库。

## 发现并修正的实际问题

**Boreas 静态外参不能用单位矩阵占位，安装倾角也不能写成0。** 现在要求读取 `P_camera.txt`、`T_camera_lidar.txt`、`T_applanix_lidar.txt` 三份标定。由矩阵链得到真正的 camera→Applanix，再将官方 right/forward/up 转为统一 forward/left/up。缺标定文件直接报错，使用非刚体/反射/非有限矩阵也报错。

本地序列的相机安装校正角为 roll = −0.029615°、pitch = 1.047051°；相机在统一 ego 中的平移为 `[0.630789, −0.029283, −0.110947] m`。这些来自**静态安装标定**，不来自逐帧 GPS/IMU 姿态。矩阵文件名中的 lidar 仅是标定链的参考坐标系，不是模型输入传感器。

已有 Boreas prepared manifest 保存了旧0倾角时，需重新执行预处理。仅更新代码不会自动重写旧 manifest，也不能将旧运行记录宣称成修正后结果。

同时新增：KITTI 时间戳有限且严格递增检查、缺失帧时间戳与超差帧的明确错误；Boreas GPS覆盖/坐标单位/重复相机时间戳/真实PNG尺寸检查；完整刚体标定检查。KITTI 的 `oxts_interpolated` 与 `sync_linear_motion_estimate_m` 记入审计信息，后者是速度乘时间差的诊断量，**不是测得的投影误差**。

## 独立参考和数值结果

1. **KITTI：原始3×4投影公式对照。** 直接读取各日期发布的 `P_rect_02`、`R_rect_00` 和两个刚体标定，独立计算 `P_rect_02 R_rect_00 T_cam0_velo T_velo_imu`。与适配器的 `K T_cam2_imu` 比较100个三维投影探针；两日标定最大像素差 `3.41e−13 px`。测试专门保留 `P[:,3]` 的 y/z 分量，不能只取常见的 x 基线。坐标符号和矩阵方向遵循 [KITTI 官方论文的标定节及式(8)](https://www.cvlibs.net/publications/Geiger2013IJRR.pdf)。探针不是实测路面点。

2. **Boreas：用两条发布数据路径相互核对。** 一条路径直接读取 `camera_poses.csv`；另一条路径按相机时刻插值200Hz GPS平移和旋转，再乘静态 camera 安装矩阵。200帧最大平移差 `3.02e−5 m`、旋转差 `0.001969°`，插值GPS相邻时间最大间距 `5.001ms`。旋转还对照官方三个显式 passive Euler 矩阵，最大矩阵元素差 `5.55e−16`。对应 [官方格式文档](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md)、[官方旋转实现](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/utils/utils.py)、[Applanix 轴定义](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/utils/odometry.py#L49) 和 [标定加载器](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/data/calib.py)。这验证文件/矩阵配对，不提供独立绝对测绘真值。

3. **原始PNG无需重复去畸变。** KITTI只接受 `_sync/image_02` 及对应 rectified 标定；Boreas接受官方2448×2048已校正PNG，并读取 `P_camera`。随后 MIA 的 static roll/pitch 校正只是相机水平化，不是再次执行原始镜头去畸变。

4. **MIA像素/栅格坐标逐项核对。** 运行作者原始 `Camera`、`rectify_image`、`resize_image`、`pad_image`、`CartesianProjection`，并用独立的 `K Rz Rx K⁻¹` 单应与坐标梯度图检查图像校正。验证 COLMAP principal point 的 `+0.5 / −0.5` 只各做一次；最长边缩至512，padding在下方/右方；到36列特征的内参同步缩放。官方100×101投影裁掉最后一列后与我们的100×100网格逐元素相等：`x=-25+0.5c, y=50-0.5r`，没有额外半格偏移。作者代码见 [图像处理](https://github.com/MapItAnywhere/MapItAnywhere/blob/6dbfaa569c7f384204a9c4c5b915414c1c87451f/mapper/data/image.py) 与 [BEV投影](https://github.com/MapItAnywhere/MapItAnywhere/blob/6dbfaa569c7f384204a9c4c5b915414c1c87451f/mapper/models/bev_projection.py)。

5. **支持区域检查。** KITTI代表帧的官方特征支持7061格，元数据水平视锥7135格；Boreas分别7023与7103格。元数据没有排除任何官方有效格，多出的74/80格来自特征边缘双线性采样，训练/评估与模型 support 取交集后去掉。该 mask 仅表示投影范围，不能叫“没有遮挡、真的看见的区域”。MIA原算法沿图像高度汇聚，不能由该mask推断单个地面单元的遮挡。

## 仍然存在的边界

- 通过的KITTI样本 camera/OXTS记录时间差最大13.953ms；不能把论文中名义5ms同步描述当成本地实际误差上限。当前沿用发布 `_sync` 帧号对应，超过50ms拒绝，未额外用轨迹补偿曝光时差。host记录时间差也不能直接等同真实曝光时差。
- 静态安装校正不消除车辆逐帧俯仰/侧倾。为了单图推理协议，动态GT姿态只用于离线地图摆放，不进入模型输入。由此引起的坡道误差需要单独研究视觉重力估计；本次没有用GT姿态掩盖它。
- MIA官方最长边resize对短边取整，内参仍使用名义等比例缩放。保留作者行为；短边存在小于半个输出像素的取整差，不应误称严格连续尺度的完美相等。
- 本次没有用独立实测道路边缘/建筑角点证明OSM的绝对位置准确。OSM年代、道路渲染宽度、标签缺失及Boreas地图高度基准仍是标签误差来源。
- 本页未替代nuScenes的六相机异步曝光核查；nuScenes审计单独记录。CPU数值检查不等于已经测试服务器CUDA。

## 重跑

普通无数据检查：

```bash
python -m unittest discover -s tests -p test_sensor_projection_audit.py -v
```

其中作者投影检查需要先运行 `python -m bev_osm setup` 下载固定版本源码。真实多帧审计是本机可选集成检查，需要上述KITTI审计目录、完整Boreas GPS与本地原始图片：

```bash
BEV_OSM_SENSOR_AUDIT=1 \
BEV_OSM_BOREAS_RAW=/data/boreas \
python -m unittest discover -s tests -p test_sensor_projection_audit.py -v
```

本轮8项全部通过（包括真实数据集成项）。此外，2帧KITTI和3帧Boreas实际通过完整作者MIA权重的CPU前向：BEV为`1×128×100×100`、decoder输出为`1×6×100×100`，均为有限数值；这是输入链路测试，不是精度评估。正式数据集使用正常 `preprocess` 入口，不能将本机审计子集当成新的训练/测试划分。
