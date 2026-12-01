# 模型输入与训练标签

公共命令读取 UTF-8 JSONL manifest，每行一张单图或一组环视。下例仅演示协议；相机数值必须由真实标定生成，不能复制到另一台相机。

```json
{
  "id": "my-sequence/frame0001",
  "dataset": "kitti",
  "scene_id": "my-sequence",
  "split": "test",
  "grid": {
    "height": 100, "width": 100, "resolution": 0.5,
    "origin_row": 100, "origin_col": 50, "frame": "front_camera"
  },
  "views": [{
    "image": "/data/my-sequence/image_02/data/frame0001.png",
    "camera": {"model": "PINHOLE", "width": 1242, "height": 375,
               "params": [721.5377, 721.5377, 610.0593, 173.354]},
    "roll_pitch_degrees": [0.24405366, -0.48201075]
  }]
}
```

保存时每个对象占一行。相对图片路径以 manifest 所在目录为基准。`dataset` 必须为 `kitti`、`boreas`、`nuscenes`，当前评估入口校验它与检查点训练配置一致；不是任意名称。训练和推理网格必须相同。

`camera.params` 为 MIA/COLMAP 约定的 `[fx,fy,cx+0.5,cy+0.5]`，其中 cx/cy 是数据集通常的像素中心约定；预处理已经处理，不能再次加0.5。`roll_pitch_degrees` 仅为静态安装/固定校正，不是逐帧真值姿态。

nuScenes 必须提供六个 view，各含唯一的 `channel`（CAM_FRONT等官方六相机名）和真实 `T_ego_camera` 4×4 矩阵，变换相机 RDF（右、下、前）到 ego FLU（前、左、上）。网格为200×200、原点行列100、frame为ego。原始位姿和 GPS 不放入 views。六视图位置、方向和顺序由预处理读取官方表，不手填猜测。

## 推理路径

`predict` 只产生 `id / views / grid` 批次，既不打开 GT 栅格，也不打开结构 metadata。共享视觉模块输出：

- `bev`: B×128×H×W 原始图像 BEV 特征；
- `support`: B×1×H×W 模型有效域；单前视为MIA投影域，环视为学习式米制输出域，均不代表遮挡可见性。

模型输出 `prob`: B×6×H×W，顺序 road、crossing、sidewalk、building、terrain、parking。每层独立概率，最终显示采用固定0.5阈值及原生类别覆盖顺序；保存的 NPZ 保留全部六层。模型不会因绘制颜色覆盖而丢掉重叠标签。

## 训练和评估扩展字段

带标签的 manifest 另加：

```json
{"target": "targets/0000000.npz", "stars": "metadata/0000000.json"}
```

NPZ 含六层 `target`、单层二值 `support`/`target_valid`，以及 DiffMap 的源实例和方向标签、LDPoly 顶点热图。Star 元数据为 `{ "stars": [...] }`，详情由预处理负责。不要手工用预测结果充当标签。模型训练实际监督域为标签有效域与模型有效域的交集。nuScenes新数据需标记 `support_policy: full_ego_roi`，整个方形参与监督；NPZ另存 `projection_support` 为旧相机几何范围诊断，不送入模型，也不充当可见性真值。

`evaluate` 在输出预测后才用这些字段算分；目标不会经过 `visual_inputs()` 的白名单。测试覆盖禁止读取 GT 的推理模式、源地理信息隔离、标签形状和 split 重叠。

一个 scene 不能跨 split。同城不同场景可以分别训练/验证；只有启用 `--strict-region-holdout` 并提供经过检查的 regions 分组时，才额外拒绝 region 重叠。代码不能仅凭字符串分组证明地理上没有交叠。
