# nuScenes：DINO + HDMapNet式环视

默认流程：

```text
6张RGB + 静态内参/外参
→ MIA原始预处理与DINOv2 ViT-B/14图像编码器
→ 每相机128×36×36特征
→ 六个独立空间MLP（Linear–ReLU–Linear–ReLU，通道共享空间权重）
→ 每相机128×40×40局部俯视特征
→ 按静态外参对齐到共同米制网格 → 逐位置max融合
→ 双线性上采样：128×200×200 BEV
→ MIA / DiffMap / LDPoly / Star任务头
```

输出保持0.5m/格、前后左右各50m，车辆在(row=100,col=100)，前方朝上。GT只用于训练；推理只需图像和静态标定。不输入LiDAR、导航OSM、GPS或逐帧位姿真值。

## 与原方法的对应关系

依据 [DiffMap v2](https://arxiv.org/html/2405.02008v2) 的HDMapNet camera基线，以及 [HDMapNet官方视角变换](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/model/hdmapnet.py) 与 [IPM/max融合](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/model/homography.py)。独立实现保留两层空间MLP、标定对齐、max融合和上采样。它不是LSS，也不是直接对RGB做地平面单应变换。

任务改动明确如下：

- 按用户要求用MIA的DINOv2和128通道特征头替代原图像骨干，保留MIA图像预处理/静态roll-pitch校正。
- 原HDMapNet常用60×30m输出，本任务改为100×100m；MLP输出边长仍取最终网格的1/5。
- 为避免移植原实现中绑定特征像素的偏移/比例，局部预测网格显式定义为横向[-80,80]m、前向[-5,80]m的40×40个单元中心。该范围覆盖环视目标的70.7m对角距离及静态安装偏移，不改变最终地图范围。
- 对齐使用水平化相机坐标和静态安装位置；中间网格100×100，最终200×200。中间网格按最终首尾像素中心定义范围，配合 `align_corners=True` 上采样，保持边缘及内部像素的米制位置；不使用全局位姿修正。
- 原MIA尺度分类与极坐标BEV投影不参与新环视路径。KITTI/Boreas保留原路径。

这是按任务改造的HDMapNet-style视觉入口，不是原作者整套配置/权重的原样复现。没有把新增随机MLP称为预训练环视模型。

## 训练和数据

无需新CLI开关，`--dataset nuscenes`自动选择该入口。六相机由 `channel` 固定排序，缺失/重复直接报错。各方法继续使用现有阶段和损失。

`vision.policy`仅控制预训练MIA部分：`official`保留作者部分解冻策略，`all`解冻DINO，`frozen`冻结DINO。新增六个MLP必须学习；Star在structure阶段学习MLP，在map阶段固定MLP，训练集特征统计不重复拟合。

预处理为完整方形保存六层弱OSM标签；原几何范围保存在独立的 `projection_support` 里。训练/评估必须使用新标记 `support_policy=full_ego_roi` 的数据，旧掩码数据会明确报错，重新预处理到新目录即可。仍不能把OSM缺失当作可靠空地真值。

完整方形是**预测域**，不是“全部可见”。静态标定也不能解决遮挡、远处分辨率或六相机曝光时差。新旧环视结果支持域不同，不能直接比较旧83%域与新全域的IoU；比较应统一评估域并标明。

旧检查点未指定 `vision.surround` 时继续加载旧MIA warp结构，严格检查权重。新配置不能静默装入旧检查点。新环视没有零训练的官方权重，因此默认nuScenes禁止 `export-mia`；先训练再评估。

`inspect --features`默认加载DINO预训练权重和未训练MLP，只用于接线/计算域诊断，报告明确标记“未训练”，不能将其PCA图作为语义预测效果。
