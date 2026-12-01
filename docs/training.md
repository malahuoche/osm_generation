# 训练与测试参数

最短运行流程见 [README](../README.md)。以下选项只在调整训练或迁移服务器时需要。

## 默认配置

| `--method` | 训练阶段与默认轮数 | MIA视觉模块 |
|---|---|---|
| `mia` | `map`：50轮 | 作者策略：前10个DINO块冻结，后2块及BEV投影可训练 |
| `diffmap` | `codec`：30轮 → `generator`：30轮 | 生成阶段全部可训练 |
| `ldpoly` | `map`：850轮；直接加载冻结的KL-f8 | 全部可训练 |
| `star` | `structure`：50轮 → `map`：50轮 | 预训练MIA冻结；环视新增MLP先训练后冻结 |

不传 `--stage` 就按上表依次运行。四种方法共享预处理产生的六层GT和划分；完整参数及论文适配边界见 [methods.md](methods.md)、[mia-star.md](mia-star.md)。DiffMap是依据公开论文机制的独立实现，未获得可核实的作者完整配置；不能称为原作者代码或论文精度复现。

当前默认FP32、单设备，无DDP/AMP。DiffMap参考配置约11亿参数，LDPoly主U-Net约2.96亿参数；环视和六类训练还会增加激活内存。服务器完整训练尚未实测，先用单步检查确认显存：

```bash
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/check-diffmap \
  --device cuda --batch-size 1 --max-steps 1
```

`--max-steps` 只检查运行链路，输出标为未完成，不能用于性能结论。正式训练使用新的输出目录并去掉该选项。

## 常用覆盖项

```bash
python -m bev_osm train --method mia --dataset kitti \
  --data data/prepared/kitti --out runs/mia-kitti \
  --device cuda --epochs 50 --batch-size 2 --lr 1e-4 --workers 4
```

- `--epochs`、`--batch-size`、`--lr` 覆盖所有选中阶段；不会更换网络结构。
- DiffMap默认codec batch为8、generator batch为1；显式 `--batch-size 1` 会将两阶段都设为1。
- LDPoly默认基础学习率乘图像batch；显式 `--lr` 是最终学习率，不再乘batch或类别数。
- 更细设置写在YAML并传 `--config server.yaml`。方法默认值在 `configs/methods/`，数据集设置在 `configs/datasets/`，外部源码/权重路径模板为 [server.example.yaml](../configs/server.example.yaml)。相对路径相对于执行命令的位置。

## 分阶段与续训

只有需要分别安排两阶段时才使用：

```bash
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-codec \
  --stage codec --device cuda
python -m bev_osm train --method diffmap --dataset kitti \
  --data data/prepared/kitti --out runs/diffmap-generator \
  --stage generator --init runs/diffmap-codec/codec.pt --device cuda
```

Star对应 `structure` → `map`。后阶段缺少前阶段权重会报错；旧compact模型权重不能用于当前完整网络。

中断后，在原训练命令末尾加 `--resume`。输出目录、配置、manifest与资产路径必须保持相同；它恢复模型、优化器、调度器、随机状态和批次位置。改变数据或训练配置应启动新实验。

训练保存 `last.pt`、各阶段权重、`config.json`、`provenance.json`、`progress.json`；全部阶段完成后生成 `complete.json`。默认采用最后一轮权重，不根据测试集选模型。

## 测试与原版MIA对照

```bash
python -m bev_osm evaluate --checkpoint runs/mia-kitti/last.pt \
  --data data/prepared/kitti --split val --out runs/val-mia-kitti --device cuda
```

将 `evaluate` 换成 `predict` 可只做推理：不打开GT或结构标签。无GT输入的manifest格式见 [input-contract.md](input-contract.md)。默认KITTI及nuScenes开发评估用 `--split val`，Boreas用 `--split test`；自定义协议以自己的TXT列表为准。

输出包含六层概率 `predictions/*.npz`、评估指标 `evaluation.json`、图像对照 `index.html` 和PNG。概率采用固定0.5阈值显示，不做形状美化；IoU、边界F1和道路clDice不能单独证明每个路口连接正确。`--limit` 只评估标记过的子集。

原作者MIA mapper无需本地训练：

```bash
python -m bev_osm export-mia --dataset kitti --out weights/mia-original-kitti.pt
python -m bev_osm evaluate --checkpoint weights/mia-original-kitti.pt \
  --data data/prepared/kitti --split val --out runs/val-mia-original --device cuda
```

`export-mia`用于KITTI/Boreas原作者预训练对照。nuScenes默认采用DINO + HDMapNet式学习视角变换，新增MLP没有预训练权重，必须先运行 `train`，不能用 `export-mia` 导出为原版预训练模型。旧检查点未记录新frontend时仍按旧融合结构读取。

nuScenes四个方法自动选择相同环视入口，无需额外开关。`vision.policy`控制预训练DINO部分；新增MLP始终训练，Star只在structure阶段训练它、map阶段冻结。旧nuScenes预处理结果须换新输出目录重新生成，避免沿用不完整范围的监督掩码。

跨服务器评估可通过 `--config server.yaml` 重定位外部源码与预训练权重。原始图片绝对路径也必须可访问；重新预处理比沿用另一台机器的路径更直接。

测试与实际验证范围见 [validation.md](validation.md)。第三方来源与许可证见 [THIRD_PARTY.md](../THIRD_PARTY.md)。
