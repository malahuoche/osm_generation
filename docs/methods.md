# 四种方法的实现边界

所有方法使用同一米制网格、相机坐标约定和六个可重叠 OSM 类别。单前视图与六环视图的区别在视觉 BEV 提取与相机外参融合；生成器不读取真实 OSM、GPS、LiDAR 或当前帧姿态真值。OSM、实例 ID、几何切线和多边形顶点只属于训练监督。相机标定和由投影计算的 support 属于推理输入，不等于“实际无遮挡可见”的证明。

## DiffMap：完整机制的独立论文实现

入口：`bev_osm/methods/diffmap.py::DiffMapMethod`。实现依据是 [DiffMap v2](https://arxiv.org/html/2405.02008v2) §III-B/C 和 §IV-A。尚未找到并验证作者完整实现及权重，因此这里不称“官方代码复现”或宣称复现原论文精度。旧的 compact codec、宽度32网络、FM 对照均不在这个入口中。

流程：六层 GT → VQ-f8 编码器 → 连续潜变量；训练时加噪 → 由视觉 BEV 条件化的双分支 U-Net → clean latent 与 epsilon → VQ 最近邻投影 → 冻结地图解码器 → 语义、实例嵌入、方向三头。推理从高斯噪声起步，不输入 GT。

保留的论文机制：

- 地图 VQ 压缩与生成器分阶段训练，压缩8倍。
- 同一个 U-Net 编码器、两套独立完整解码器；并非一个末端卷积拆成两个输出。
- 同时使用空间 BEV 拼接与各分辨率的 BEV key/value 交叉注意力。
- clean 与 noise 的两个 MSE；解码地图的语义、实例、方向监督；完整 ResNet18 BEV baseline 的辅助三项监督。
- 使用 v2 引用的 DDM 双预测采样机制，默认20步、独立采样3次后平均语义概率。

### 架构参数来源及未公开项

论文说明 codec 和 U-Net 均8倍下采样，但未完整公开通道宽度、码本大小、attention heads、codec 接口细节与冻结设置。这里保留完整 LDM 组件，显式固定下列参考配置，而不把它们说成已验证的 DiffMap 作者参数：

| 组件 | 本仓库完整参考配置 | 来源/适配 |
|---|---|---|
| VQ codec | ch128；mult `[1,2,2,4]`；每层2残块；中间注意力；latent4；码本16384；quant/post-quant 1×1 | [CompVis VQ-f8/LDM 配置](https://github.com/CompVis/latent-diffusion/blob/main/configs/latent-diffusion/cin-ldm-vq-f8.yaml) 的完整参数族；输入6层、解码128特征是任务适配 |
| 双分支 U-Net | width256；mult `[1,2,4,4]`；每层2残块；head channel32；cross-attention 深度1 | LDM 完整块；第4层用于满足 DiffMap 的8倍 U-Net；复制独立 decoder 为论文双分支 |
| 地图三头 | semantic6；instance16；direction37（36方向+背景） | [HDMapNet 训练实现](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/train.py) 的监督形式；六层独立 BCE 允许 OSM 类别重叠 |
| 辅助 baseline | ResNet18 的 stem、layer1–3，各2个 BasicBlock；语义/实例/方向分别有完整的4倍 skip融合与2倍上采样分支 | 按 [HDMapNet BevEncode 架构](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/model/base.py) 用 torchvision 标准算子独立组合，未使用2层卷积替代 |
| codec 量化 | VQ loss + 0.25 commitment，梯度更新码本；无 EMA/kmeans/warmup | 损失形式对应 DiffMap Eq.7；beta=0.25来自 LDM 参考，不是 DiffMap 公开数值；不是前期 compact VQ 的训练方案 |
| latent 接口 | encode 返回 prequant；decode 先最近邻量化并用 straight-through 梯度 | [LDM VQModelInterface](https://github.com/CompVis/latent-diffusion/blob/main/ldm/models/autoencoder.py) 的接口。不能断言 DiffMap 作者内部亦完全相同 |

本仓库的完整 codec 不兼容旧 compact VQ 或旧 f4 diffusion checkpoint；必须重新训练和保存完整配置。Codec 输入右/下补零到64的倍数，保留原有米制采样与相机原点，不拉伸图像。Decoder 全分辨率算完后再裁回原网格。

本配置的 meta-device 结构检查得到 DiffMap 总参数 **1,108,479,792**，其中 codec **67,865,650**，完整辅助 baseline **8,052,283**。生成器共用编码器和中间块约2.60亿参数，两套独立完整 decoder 各约3.85亿参数，未意外复制第二套编码器。参数对象检查也未发现重复注册的共享权重。这个大容量来自明确选择的全尺寸 LDM 参考配置，不代表作者未公开模型的参数量。服务器内存和训练预算应按这个配置估计，不能沿用 compact 试验预算。100×100和200×200网格分别产生4×16×16和4×32×32潜变量；codec先解码至128×128或256×256特征，再裁回原网格。

辅助 baseline 保留作者 BevEncode 实际使用的全部层；作者也没有使用分类 ResNet18 的 maxpool、layer4和分类器，因此没有将这些无用层加入模型。它对各任务分别解码，与 DiffMap 生成支路分别计算三项监督。本任务仅将输入改为128通道 BEV、语义输出改为6层，并将非8倍数网格右/下补齐后裁回。HDMapNet 公开 forward 中方向分支误调用 instance 的第一级上采样；这里使用已经声明的独立 direction 上采样分支，明确不复制此笔误。此结构是独立组合实现，不直接分发其 GPL-3.0 源文件。

训练策略显式选择：codec 阶段仅训练完整 VQ 与重建语义头；generator 阶段冻结 codec，通过其解码器保留对 latent 的梯度。生成器的 semantic head 从已训练 codec 语义头初始化，实例/方向头及视觉辅助头训练。视觉模块是否冻结由公共 `vision.policy` 控制；不能把所有设置都称为 DiffMap 原文已指定。

训练轮数并非猜测：[DiffMap §IV-A3](https://arxiv.org/html/2405.02008v2#S4.SS1.SSS3) 明确写出 VQ **30 epoch**，AdamW 初始5e-6、batch8、LambdaLR指数因子0.95；生成器再训练 **30 epoch**，AdamW 初始2e-4，在总轮数的0.7、0.9、1.0处按1/3衰减。公开实验使用8张 RTX A6000。配置中已将 codec 阶段设为batch8，调度每轮更新；原文未说明batch8是全局还是每GPU、LambdaLR按step还是epoch更新，也未单独写生成器batch。生成器batch1是本项目内存预算，不声称作者值。本仓库沿用30+30轮，但迁移后的六层数据、视觉特征、网格和声明的参考架构均有变化；相同轮数不意味着相同总训练步数、算力或结果。

DDM 根据[原始论文](https://arxiv.org/html/2306.13720v3)常数漂移形式独立实现：

`z_t = (1-t) z_clean + sqrt(t) epsilon`。

从 `t` 退到 `t-s` 的均值为 `z_t + s*clean_hat - s/sqrt(t)*epsilon_hat`，方差为 `s*(t-s)/t`。末步不强行替换成 clean head。均匀20步、`1000*t` 时间嵌入、概率平均、support 损失掩码是明确实现选择；采样器数学有原文支持，不等同于已拿到作者缺失的采样代码。

### 必需的训练标签

`batch.target` 为 `B×6×H×W`；`batch.support` 为 `B×1×H×W`。

`batch.extras` 必须包含 `road_instance`、`building_instance`、对应的 `*_instance_valid`、`road_direction_fwd`、`road_direction_bwd` 和 `direction_valid`。这些都是 `B×H×W`。实例来自源 OSM 对象；切线来自源道路线，bin1..36，0表示背景。它们不是车道行驶方向。路口切线冲突、缺标签和不可靠实例必须标 invalid，不能从预测连通域造出 GT 实例。源码会报告有效监督像素数；全 invalid 不能解释为已实际训练三项结构监督。

损失沿用 [HDMapNet loss.py](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/loss.py) 的判别式实例监督和双向切线监督形式。道路面和建筑的“实例”与原 HD 车道线实例不同，这是任务迁移，不是原数据集原任务的数值复现。

### 逐项复现审计（2026-12-01）

再次检查了用户提供的 [tanishqkancharla/diffmap](https://github.com/tanishqkancharla/diffmap)：其 README 是 `product-doc` 视觉文档工具，包含 Node/TypeScript 界面，不是 Jia 等人的地图生成模型。本次检索仍未找到可核实的 DiffMap 作者完整配置或权重；这不是“作者一定未开源”的断言。

同时下载并检查了 arXiv [v1源包](https://arxiv.org/src/2405.02008v1)和[v2源包](https://arxiv.org/src/2405.02008v2)，分别包含10和9个文件，均没有Python/YAML模型配置，也没有补充架构参数的附录。源码中被注释掉的其他任务草稿不作为本方法证据。源包 SHA256 分别为 `b30e39f294da6e95d6b31dd4e6ce04eff8081a721584bb9d041a259eaf94fd01` 和 `fdee79d31426b2a1a90966ea1f917c5346130da7722c278084be8270edb55b47`，可独立下载核查。

| 项目 | 已核实的作者说明 | 当前实现与尚未确认的边界 |
|---|---|---|
| 版本/采样 | v1 §III-C2为DDIM；v2改引DDM [29] | 本实现针对v2。v2 `root.tex` 第346行改引DDM，348–361行将旧DDIM公式注释，未增加新的显式转移公式；并非HTML丢失。常数漂移forward、连续均匀t、均匀步长依据DDM原文，而不是已拿到DiffMap作者sampler |
| 分辨率/结构 | codec8倍、UNet8倍、padding64；Fig.3双decoder | 已满足。代码复制两套完整解码块，共用编码器与中间块；不会把双输出卷积冒充双decoder |
| 条件注入 | Eq.5拼接；Eq.6 BEV作为K/V；正文写各层cross-attention | 已实现。Fig.3图注仅强调双decoder，精确插入层数仍未公开；目前遵循正文对encoder/middle/decoder各尺度注入，不根据示意图擅自删层 |
| 未公开架构维度 | 只给latent维度符号，未给数字；未列码本大小、通道表、head数 | `4/16384/ch128/width256/head32`等是前表列明的CompVis参考值。该参考U-Net原配置为3层，我们为论文8倍下采样扩为4层；**1.1B绝不能称作者原版参数量** |
| 量化/latent接口 | Eq.7为reconstruction+VQ+beta commitment | 采用[CompVis VQModelInterface](https://github.com/CompVis/latent-diffusion/blob/main/ldm/models/autoencoder.py)的prequant编码、decode最近邻投影和STE；DiffMap的beta、pre/postquant生成接口及latent normalization未确认。当前无额外latent归一化 |
| 三头/损失 | §III-B3说明MLP三头；Eq.8两个等权MSE；Eq.9包含baseline辅助监督 | 完整三头已接入。instance16/direction37、margin .5/3、pos_weight2.13和direction权重.2来自[HDMapNet配置](https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/train.py)，不是DiffMap明示数值。生成地图与直接BEV分支各自map loss等权也是显式选择 |
| codec重建 | Eq.7重建likelihood未指定具体分布 | 六层可重叠目标使用独立Bernoulli BCE，正类权重1；不添加原文未报告的GAN/LPIPS。这保留VQ机制，但不是作者未公开损失的逐行复现 |
| 优化/冻结 | 两阶段轮数、AdamW、初始LR与调度因子公开 | 公开项已写入配置。weight_decay .01、torch默认betas(.9,.999)/eps1e-8、clip5、codec在第二阶段冻结、语义head权重转移均未获作者配置证实；clip5仅有HDMapNet参考依据 |
| 推理结果 | §IV-A4明确20步、3次取均值 | 已实现。对概率还是logits平均未说明，当前取sigmoid概率平均；推理只读图像BEV/support，GT与结构标签均不读 |

六层 OSM、0.5m/格、MIA视觉提取器、单前视/相机环视融合与源OSM实例监督是用户任务要求的迁移。原论文主要评估0.15m网格上的车道边界/分隔线/人行横道，不能用相同方法名称掩盖目标、分辨率与视觉backbone的变化。所有未确认项都保留明确注释；未取得作者配置前，结论是“尽量遵循v2公开机制的全尺寸独立适配”，不是“已完整复原作者模型与精度”。

## LDPoly：复用作者完整网络的六类栅格适配

入口：`bev_osm/methods/ldpoly.py::LDPolyMethod`。作者仓库 [HeinzJiao/LDPoly](https://github.com/HeinzJiao/LDPoly)，锁定提交 `6f9d3419755704c12ee7de0f2c024cb083dd23f7`。原始论文 [LDPoly](https://arxiv.org/abs/2504.20645)。作者代码遵循 **CC BY-NC-SA 4.0**；其许可证和来源须保留，不得把依赖重新标为 MIT。

本实现直接调用作者完整 CEFM U-Net，而不是缩成64/128宽度。作者[固定配置](https://github.com/HeinzJiao/LDPoly/blob/6f9d3419755704c12ee7de0f2c024cb083dd23f7/configs/latent-diffusion/deventer_road_mask_vertex_heatmap-ldm-kl-8.yaml)对应：

| 组件 | 保留内容 |
|---|---|
| 双目标 | 区域 mask 和轮廓 vertex heatmap，各自 KL-f8 latent4，独立加噪 |
| CEFM | mask、vertex、视觉条件分别4→192卷积，分别加类型 embedding，再拼接 |
| 全尺寸 U-Net | width192；mult `[1,2,2,4,4]`；每层2残块；8 heads；attention rates1/2/4/8；scale-shift norm；resblock up/down；dropout0.2 |
| 压缩器 | 完整预训练 KL-f8：ch128、mult `[1,2,4,4]`、每层2残块、latent4，严格加载全部 codec 权重并冻结 |
| 训练目标 | mask noise L1 + vertex noise L1 + mask clean-latent L1 + vertex clean-latent L1，四项等权 |
| 噪声调度 | 作者 `linear` 函数：sqrt(beta) 线性插值再平方；1000步，beta从0.0015到0.0155 |
| 推理 | 作者 uniform DDIM20，eta0；索引1,51,…,951倒序；最后 alpha_previous 是 alpha_bar[0]，不改成1 |
| EMA | 作者 LitEma 维护 U-Net；每次 optimizer step 后更新，推理临时切入 EMA 后恢复；条件编码器不参与此 EMA |

作者配置的基础学习率是1e-5；[训练入口](https://github.com/HeinzJiao/LDPoly/blob/main/main.py)默认将它乘以梯度累积、GPU数和图像batch size。例如单卡batch4对应4e-5。另有10000 optimizer step的线性warmup，倍率从1e-6升到1。公共训练入口负责优化器和调度，不能把配置基础值直接当成作者所有实验的实际学习率，也不额外因本适配的六类展平而自动乘6。

[LDPoly §5.1](https://arxiv.org/html/2504.20645v1#S5.SS1) 明确报告 **850 epoch**、batch4、初始4e-5，并在epoch650降到4e-6，同时使用early stopping。作者仓库配置的10000步warmup后恒定调度与这段文字不同。本项目默认采用850轮上限、作者仓库base1e-5及warmup规则；它不是逐项重现论文所述650轮降学习率/early stopping的协议，训练记录必须保留实际停止轮数与调度配置。

已完成 meta-device 结构检查：带六类embedding的原192宽度 U-Net为 **295,988,744** 参数，16×16 latent输入输出形状正确。DDIM20真值噪声oracle检查误差约4.95e-6，确认保留作者的最后alpha_bar[0]；这属于公式/接口检查，不是训练精度。DiffMap DDM20真值oracle误差约2.38e-7，同样不代表图像生成效果。

可重复检查已保存于 `tests/test_full_methods.py`：14项测试覆盖两种网格下的完整网络 shape、参数量、独立 decoder、DDM20 oracle、末步双头残差、DDIM20索引、不拉伸网格的 padding、论文训练数值、VQ stop-gradient/STE及HDMapNet实例分离系数。运行 `python -m unittest discover -s tests -p test_full_methods.py -v`。全部大网络只创建 meta tensor，不分配十亿参数的存储；缺少固定版本 LDPoly source 时相关架构测试会明确 skip，不能将 skip 当成已通过。DDIM 的1000采样步会因作者索引加1越界而明确拒绝，默认20步不受影响。

### 六层及视觉条件的必要适配

原任务是航拍 RGB→道路 mask+polygon vertices。本任务每个类别保持原来的两个4通道 latent，六个类别共享同一完整192宽度网络，通过作者 U-Net 已有的类别 embedding 分支区分类别。训练将 `B×6` 展平成批；推理依次生成六类，避免同时保留六类激活。这不会缩减网络宽度或层数，但增加总采样计算量，也没有声称原作者做了六类共享训练。

每层0/1区域与0..1顶点热图分别转换为−1..1并重复RGB三通道，经过同一个冻结预训练 KL-f8。训练从 posterior 采样；推理将RGB解码结果取通道均值并映射回0..1。不是六层颜色合成图，不使用 SDF，也不以道路中心线代替轮廓顶点。只提供最终栅格及预测顶点热图；原论文后续多边形化不是此任务栅格输出的必需步骤。

视觉条件替换成相机图像产生的 BEV：完整 KL-f8 条件编码器继续采用ch128和原残差层，只将输入卷积改为128 BEV通道+1 support；其余 encoder 从 KL-f8 初始化，再使用可训练8→4投影。它替代作者的航拍RGB条件编码器，保留完整 encoder 容量。条件每帧只算一次；所有采样步骤复用同一条件。原始MIA mapper输出不是此条件。

输入在原网格右/下补齐到128的倍数，不改米/格；f8 latent须兼容作者五层 U-Net。Support 外区域仅作为未标注域排除损失，不把白色空白强称为空地。首次训练 minibatch 分别确定 mask/vertex 的 `1/std` latent scale并保存；validation/test 不拟合统计。由于六类任务有投影范围限制，std和latent损失仅统计 support 覆盖区域，这是明确的域掩码适配。

`extras.vertex_heatmap` 必须为 `B×6×H×W`，由每类源多边形轮廓的真实顶点生成 Gaussian 最大值热图。可额外提供 `vertex_valid`。如果仅有栅格，可对每类边界做明确记录的轮廓提取与简化，但这属于栅格推导标签，不得称为原 OSM 顶点。禁止把三角 support 裁剪边缘当物体的真实轮廓，也禁止用路口中心或骨架端点代替 polygon vertices。热图 sigma 应按米制网格记录；作者航拍配置用5像素，不能不加说明就把它等同于0.5米栅格上的相同物理尺度。

`assets.kl_checkpoint` 必须指向可信来源的 KL-f8 权重，可填写 `assets.kl_sha256` 固定文件。缺失或形状不匹配会直接报错，不会静默使用随机codec。推荐从 [CompVis KL-f8](https://ommer-lab.com/files/latent-diffusion/kl-f8.zip)或作者公开数据/权重包取得，记录来源和 SHA。未经逐字节比较，不能断言两个分发包完全相同。

当前此处记录的是架构及协议。完整方法尚未完成大数据训练，不能套用旧 compact/小规模实验指标，也不能据此声称达到原论文性能。
