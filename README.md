# PC-MoE · 少样本类增量学习

PC-MoE 在冻结的 CLIP ViT-B/16 上学习残差专家。每轮先按层检测并完成专家适应，再用冻结编码器重提该轮支持图像，最后在全部已见类别上执行一次视觉原型分类。整轮复用专家时同样建立新类原型。

[论文方法、公式与贡献边界](docs/PC-MoE-method.md) 是三个正式配置共用的数学定义。

| 方法位置 | 实现位置 | 关键行为 |
|---|---|---|
| 3.1 视觉表征 | models/clip/model.py、models/pcdmoe.py | B8–B11 全专家软路由，视觉与语义监督，视觉几何保持 |
| 3.2 持续适应 | engine/engine.py、models/pcdmoe.py | 逐专家计算类内中位数，再取专家最小值。RD、FOMAML、独立训练与历史准入 |
| 3.3 原型校准 | models/bimc.py、models/pcdmoe.py、models/prototype_statistics.py | 统一多尺度投影、类内白化、语义关系图及五样本校正 |
| 3.4 全局分类 | Runner._deployment_classifier、Runner.inference_task_bilevel | 在 Base 训练集拟合共享方向权重，图像和视觉原型统一余弦分类 |

## 统一读出

v8 的三套正式配置共享 Base 迁移监督、学习率、增量保持损失、FOMAML、原型估计和全局评分规则。协议、数据路径、硬件、检查点目录与对照基线各自独立。Base 元训练使用临时训练子集拟合的度量和语义图，留出的 Support 与 Query 不参与这次拟合。部署时，使用全部 Base 训练样本估计类内协方差和语义预测残差。每个新类在首次出现时用自己的支持集均值和来自 Base 的语义条件均值估计图节点。历史节点冻结，后续只重建全图关系。原来固定的方向衰减改为 Base 交叉熵拟合的一项共享度量参数。

每次从归一化的 224 像素图像及其 160 像素中心裁剪各取原方向和水平翻转。每个视图先单独归一化，四向量相加后归一化。支持图与查询图共用 BiMC.visual_readout。PROTOTYPE_VIEWS 为 2，表示训练侧使用两种朝向，每张原图只计一次。

保留双视图训练库以延续旧版的专家训练、锚点保持和准入条件。四视图部署库在冻结后单独估计，拟合时保存并恢复随机数状态。两者共用 Runner._fit_relation_space 的公式，各自在 Base 阶段估计一次度量和图权重。历史原始中心固定，语义图每轮重建。推理不融合训练库或文本分数。相较旧版双视图，另两个数据集每张部署图像的视觉前向次数从两次增至四次。

## 运行

从仓库根目录运行。使用与设备匹配的 PyTorch 及 torchvision，并安装 numpy、scipy、scikit-learn、yacs、tqdm、ftfy、regex、Pillow、packaging。首次加载需提供 CLIP ViT-B/16 权重或允许程序下载。

| 数据集 | Base 类别 | 增量协议 | DATASET.ROOT 下的路径 | 检查点目录（在 checkpoints 下） |
|---|---:|---|---|---|
| CUB200 | 100 | 10 轮 × 10 类 × 5 张 | CUB_200_2011/images.txt | pcmoe_cub200_relation_v8 |
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_relation_v8 |
| MiniImageNet | 60 | 8 轮 × 5 类 × 5 张 | miniimagenet/images 和 miniimagenet/split 下的 train.csv、test.csv | pcmoe_miniimagenet_relation_v8 |

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
~~~

配置从低到高依次为 main.extend_cfg 默认值、数据集 YAML、同目录下由 _BASE_ 指定的 pcdmoe.yaml、各数据集训练配置及命令行覆盖。数据集路径在 configs/datasets 下维护。可在命令末尾追加 `DATASET.ROOT /path/to/root DEVICE.GPU_ID '0;'`。CUB200 保留原 GPU 编号和验收基线。正式方法配置集中在 configs/trainers/pcdmoe.yaml。

同一实验始终沿用相同的支持集清单、标签顺序和类别描述。MiniImageNet 的标准 WNID 使用固定映射，其他标签按训练 CSV 首次出现顺序编号，测试 CSV 复用该映射。若图像顺序或类别映射改变，需要重新生成独立的清单与检查点。

## 检查点与评估

**已有统一版 v7 全套检查点。** 用下面的只读回放逐轮加载历史编码器，复用每轮保存的视觉方向、Base 度量和图权重。由于 v7 未保存原始均值长度和完整协方差，需要在各轮重读当轮的训练支持图像。每次只使用当前及历史信息。用同一批测试特征同时计算 v7、v8，保留旧检查点和原始支持集清单。日志写入新的 v8 目录，不会生成 v8 训练检查点。目录必须包含 session_00.pth 及所有待评估轮次。

~~~sh
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml --replay_v7 checkpoints/pcmoe_cifar100_multiscale DATASET.ROOT /data/lx/fscil/data/CIFAR_100
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml --replay_v7 checkpoints/pcmoe_miniimagenet_multiscale DATASET.ROOT /data/lx/fscil/data
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --replay_v7 checkpoints/pcmoe_cub200_relation_v7 DATASET.ROOT /data/lx/fscil/data/CUB_200_2011
~~~

- **从头训练**执行上方“运行”中的命令。完整训练才包含新的 Base 与元学习目标。
- **迁移旧 Base** 时用 --resume 指定原 session_00.pth，保持新旧输出目录不同。程序保留原来的专家、RD、历史模板及训练库，重建部署库、重新评估 Base，再按新配置训练增量轮。旧阶段已完成的训练不会重做。旧 768 维 hidden 检查点仅支持这种迁移。v8 增量文件可按原 v8 配置直接续训。
- **回放 v5** 仍可使用 --resume 指定 Base 文件以及 --replay_v5 指定历史目录。所有回放只应使用自己可信的检查点。
- 如果 [Frozen-v7] 的 saved 和 reproduced 不一致，先核对清单、图像顺序、数据预处理和计算精度。不要混用来自不同运行的历史文件。

### 解读同一批特征上的分数

| 日志字段 | 计算方式 |
|---|---|
| raw_acc、metric_acc、graph_acc | 原始视觉均值、白化后、在原始节点上执行图变换后 |
| before_direction_acc、v7_acc | v7 样本数校正，以及继续施加原始方向衰减 |
| conditional_acc | 新版条件估计后执行图变换，以未衰减的白化度量评分 |
| axis_strength、v8_acc、final_acc | Base 上拟合的方向权重、应用该权重后的新版分数及实际部署分数 |
| gained_vs_v7_by_task、lost_vs_v7_by_task | 各任务中相对 v7 新答对、损失的图片数 |

[Paired] 与 [Replay] 只汇总完整曲线。方向和原型的对照均不参与模型选择或分数融合。v8 从头训练日志中的 v7_acc 为同一个新编码器上的旧读出，严格复现 v7 历史曲线须使用 --replay_v7。

AA 为各轮准确率的算术平均。PD 为初始准确率减最终准确率。令初始准确率为 A0、最终轮 Base 准确率为 B、按图像数加权的增量类准确率为 N、最终增量测试图像占比为 w，则 PD = (A0 − B) + w(B − N)。[Replay-PD] 和 [Paired-PD] 会分别输出这两项，因各组准确率已四舍五入，合计可能与 PD 略有差异。常规 Novel 字段对各增量任务等权平均。运行 python -m unittest discover -s tests 检查配置、生命周期和评分。
