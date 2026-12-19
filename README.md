# PC-MoE · 少样本类增量学习

PC-MoE 在冻结的 CLIP ViT-B/16 上学习残差专家。每轮先按层检测并完成专家适应，再用冻结编码器重提该轮支持图像，最后在全部已见类别上执行一次视觉原型分类。整轮复用专家时同样建立新类原型。

[论文方法、公式与贡献边界](docs/PC-MoE-method.md) 是三个正式配置共用的数学定义。

| 方法位置 | 实现位置 | 关键行为 |
|---|---|---|
| 3.1 视觉表征 | models/clip/model.py、models/pcdmoe.py | B8–B11 全专家软路由，视觉与语义监督，视觉几何保持 |
| 3.2 持续适应 | engine/engine.py、models/pcdmoe.py | 逐专家计算类内中位数，再取专家最小值。RD、FOMAML、独立训练与历史准入 |
| 3.3 原型校准 | models/bimc.py、models/pcdmoe.py | 统一多尺度投影、类内白化、语义关系图及五样本校正 |
| 3.4 全局分类 | Runner._deployment_classifier、Runner.inference_task_bilevel | 图像和原型共享公共方向衰减，单一视觉余弦分类 |

## 统一读出

旧版 v7（4eaf9c9）在 CUB200 使用投影后 512 维四视图，在 CIFAR100 和 MiniImageNet 使用投影前 768 维双视图及另一种度量分解。三个正式配置现统一采用原有 CUB200 的 multiscale 实现。每次从归一化的 224 像素图像及其 160 像素中心裁剪各取原方向和水平翻转。每个视图先单独归一化，四向量相加后归一化。支持图与查询图共用 BiMC.visual_readout。PROTOTYPE_VIEWS 为 2，表示训练侧使用两种朝向，每张原图只计一次。

保留双视图训练库以延续旧版的专家训练、锚点保持和准入条件。四视图部署库在冻结后单独估计，拟合时保存并恢复随机数状态。两者共用 Runner._fit_relation_space 的公式，各自在 Base 阶段估计一次度量和图权重。历史原始中心固定，语义图每轮重建。推理不融合训练库或文本分数。相较旧版双视图，另两个数据集每张部署图像的视觉前向次数从两次增至四次。

## 运行

从仓库根目录运行。使用与设备匹配的 PyTorch 及 torchvision，并安装 numpy、scikit-learn、yacs、tqdm、ftfy、regex、Pillow、packaging。首次加载需提供 CLIP ViT-B/16 权重或允许程序下载。

| 数据集 | Base 类别 | 增量协议 | DATASET.ROOT 下的路径 | 检查点目录（在 checkpoints 下） |
|---|---:|---|---|---|
| CUB200 | 100 | 10 轮 × 10 类 × 5 张 | CUB_200_2011/images.txt | pcmoe_cub200_relation_v7 |
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_multiscale |
| MiniImageNet | 60 | 8 轮 × 5 类 × 5 张 | miniimagenet/images 和 miniimagenet/split 下的 train.csv、test.csv | pcmoe_miniimagenet_multiscale |

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
~~~

配置从低到高依次为 main.extend_cfg 默认值、数据集 YAML、同目录下由 _BASE_ 指定的 pcdmoe.yaml、各数据集训练配置及命令行覆盖。数据集路径在 configs/datasets 下维护。可在命令末尾追加 `DATASET.ROOT /path/to/root DEVICE.GPU_ID '0;'`。CUB200 保留原来的 Base 迁移监督、学习率、历史保持权重、GPU 编号和验收基线。通用配置不设置 CUB 专属验收目标。

同一实验始终沿用相同的支持集清单、标签顺序和类别描述。MiniImageNet 的标准 WNID 使用固定映射，其他标签按训练 CSV 首次出现顺序编号，测试 CSV 复用该映射。若图像顺序或类别映射改变，需要重新生成独立的清单与检查点。

## 检查点与评估

- 已有 CUB200 v7 多尺度检查点可正常续跑。已完成的曲线无需因本次清理重训。
- 旧版 CIFAR100、MiniImageNet 的 hidden 检查点只从 session_00.pth 迁移。恢复原始 Base 参数与训练库，丢弃旧部署库，使用 Base 训练图像重新拟合 512 维部署库和重评 Session 0，再跑增量。保留原输出目录。旧增量文件内的 768 维历史中心不能与新库混用。
- 归档的 BiMC 和 geometry 训练配置只用于对应实验。legacy 用于早期版本的只读对照或兼容路径。

已有旧版 Base 时，可分别执行下列命令。

~~~sh
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml --resume checkpoints/pcmoe_cifar100_relation_v7/session_00.pth
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml --resume checkpoints/pcmoe_miniimagenet_relation_v7/session_00.pth
~~~

已有完整 v5 历史时，可以逐轮恢复冻结编码器做只读对照。该命令需要原始 Base 和每轮增量检查点。

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v3/session_00.pth --replay_v5 checkpoints/pcmoe_cub200_relation_v5
~~~

每次运行查看输出目录内的 train_*.log。用 [Visual-Readout] 确认 multiscale 和 dim=512，用 [Session-Expansion] 及 [Expert-Admission] 区分提议与实际保留。用 [Relation-Eval] 的 raw_acc、metric_acc、graph_acc、before_direction_acc 和 final_acc 依次检查四视图原型、白化、图校准、样本数校正和最终方向衰减。shot_delta_pp 只衡量方向衰减之前的样本数校正。v5_acc、v6_acc 是双视图诊断，v7_acc 为实际结果。[Paired] 和 [Replay] 只汇总记录完整的曲线。before_direction 对应四视图完成五样本校正后的结果，v7 还包含方向衰减。测试标签只用于评估，程序不按测试结果切换读出。

AA 为从 Session 0 到当前轮的总准确率算术平均，PD 为 Session 0 准确率减当前准确率。各轮总准确率按测试图像数加权。[Baseline-Comparison] 汇总逐轮严格胜负及最终差距。运行 `python -m unittest discover -s tests` 检查配置、生命周期和评分。
