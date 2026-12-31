# PC-MoE · 少样本类增量学习

PC-MoE 在冻结的 CLIP ViT-B/16 上学习残差专家。每轮先按层检测并完成专家适应，再用冻结编码器重提该轮支持图像，最后在全部已见类别上执行一次视觉原型分类。整轮复用专家时同样建立新类原型。

[论文方法、公式与贡献边界](docs/PC-MoE-method.md) 是三个正式配置共用的数学定义。

| 方法位置 | 实现位置 | 关键行为 |
|---|---|---|
| 3.1 视觉表征 | models/clip/model.py、models/pcdmoe.py | B8–B11 全专家软路由，视觉与语义监督，视觉几何保持 |
| 3.2 持续适应 | engine/engine.py、models/pcdmoe.py | 逐专家计算类内中位数，再取专家最小值。RD、FOMAML、独立训练与历史准入 |
| 3.3 原型校准 | models/bimc.py、models/pcdmoe.py、models/prototype_statistics.py、models/session_bank.py | 统一多尺度投影、类内白化、语义关系图及五样本校正 |
| 3.4 全局分类 | Runner._deployment_classifier、Runner.inference_task_bilevel | 共享视觉度量，统一余弦分类 |

## 统一读出

当前默认使用 v13。四个视图共用冻结的视觉前缀，同时得到 MoE 特征和原始 CLIP 视觉特征。用 MoE 特征在 Base 评分中心张成空间内的投影能量分配两个视觉分量的长度。原始 CLIP 分量使用全 Base 训练图像估计的白化矩阵。逐图归一化后求类均值，按原图数量、类内散度和类间散度引入文本先验。每轮只写入新类的联合原型。推理对所有已见类计算同一个联合视觉余弦分数。文本只在构建原型时使用。

已有 v12 权重可直接使用下面的命令。将数据集名和路径改为相应配置即可。迁移从 S0 开始，保留原编码器、专家、RD 和全 Base 模板，重新计算 S0 和所有增量轮。旧目录保持不变。

~~~sh
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml --resume checkpoints/pcmoe_cifar100_relation_v12/session_00.pth
~~~

v12 让三个数据集共享训练目标与推理公式。FOMAML 只在固定的全 Base 分类器上使用两批原图互斥的训练样本。类别集合固定，内外循环都不替换任何原型。RD 按层检测，训练时只更新被触发的新增专家与对应路由列，保留历史准入检查。

新增专家的当前样本监督和部署都用四视图。224 像素原图和恢复原尺寸的 160 像素中心裁剪各取原方向与水平翻转，归一化后求和再归一化。每张原图仅计一次。每次更新前重新计算该轮特征。对每张训练原图，排除其全部视图，连同其他当前类别收到的图消息一起重算。历史锚点增加正确类间隔保持约束。

Base 的全部类均值、类内残差和文本相似度共同决定视觉先验。新类按真实原图数量和预测方差估计视觉节点，参加全体已见类的语义图传播。只新增本轮评分中心，历史行保持固定。文本用于训练和原型构建。最终按统一视觉余弦分数分类，不拟合 v10 的逐轮竞争尺度。

v12 在专家创建前记录训练集上的全局分类结果。候选专家通过历史特征检查后，还须降低排除原图后的新类交叉熵，且新类与历史锚点各自的正确数都不能下降。匹配相同原图、相同标签和相同视图。历史间隔的参照只含本轮到来前的类别，更新后的间隔包含全部已见类。

每轮冻结编码器后，利用当前真实支持图像和已保存的历史训练锚点，在语义图输出上估计三个所有新类共享的系数。即使所有层都复用也执行。只更新当前新增类别的评分方向，保护校准前已分类正确的历史训练锚点。若找不到满足条件的更新，保留初始方向。锚点保护不保证测试准确率。

## 运行

从仓库根目录运行。使用与设备匹配的 PyTorch 及 torchvision，并安装 numpy、scipy、scikit-learn、yacs、tqdm、ftfy、regex、Pillow、packaging。首次加载需提供 CLIP ViT-B/16 权重或允许程序下载。

| 数据集 | Base 类别 | 增量协议 | DATASET.ROOT 下的路径 | 检查点目录（在 checkpoints 下） |
|---|---:|---|---|---|
| CUB200 | 100 | 10 轮 × 10 类 × 5 张 | CUB_200_2011/images.txt | pcmoe_cub200_relation_v13 |
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_relation_v13 |
| MiniImageNet | 60 | 8 轮 × 5 类 × 5 张 | miniimagenet/images 和 miniimagenet/split 下的 train.csv、test.csv | pcmoe_miniimagenet_relation_v13 |

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
~~~

配置从低到高依次为 main.extend_cfg 默认值、数据集 YAML、同目录下由 _BASE_ 指定的 pcdmoe.yaml、各数据集训练配置及命令行覆盖。数据集路径在 configs/datasets 下维护。可在命令末尾追加 `DATASET.ROOT /path/to/root DEVICE.GPU_ID '0;'`。CUB200 保留原 GPU 编号和验收基线。正式方法配置集中在 configs/trainers/pcdmoe.yaml。

同一实验始终沿用相同的支持集清单、标签顺序和类别描述。MiniImageNet 的标准 WNID 使用固定映射，其他标签按训练 CSV 首次出现顺序编号，测试 CSV 复用该映射。若图像顺序或类别映射改变，需要重新生成独立的清单与检查点。

## 检查点与评估

使用与 v11 相同的训练图像、清单、类别顺序和预处理。按 CIFAR100、MiniImageNet、CUB200 顺序运行。第三个参数选择模式，第四个参数可指定单个数据集 `cifar100`、`miniimagenet` 或 `cub200`。

~~~sh
# 只读对照，单独验证原型校准
bash scripts/train_v12.sh /data/lx/fscil/data 0 replay
# 完整增量实验，从 v11 的 Session 0 开始
bash scripts/train_v12.sh /data/lx/fscil/data 0
~~~

- `replay` 逐轮加载 `checkpoints/pcmoe_DATASET_relation_v11/session_XX.pth`，要求所有轮次齐全。冻结每轮原编码器，使用训练图像构建新中心，同次评估复算原分数。保存曲线与复算曲线不一致时会报错。仅写 v12 日志，无法验证新的专家准入。
- 默认模式 `v11` 只需各数据集的 `session_00.pth`。保留 Base 编码器、RD、评分中心、统计量和 FOMAML 模板。查看 [Base-Check]，然后从第一轮重训全部增量。v11 增量文件只支持回放。
- 无旧检查点时可选 `scratch` 重训 Base。脚本拒绝覆盖已有 v13 检查点。续跑使用上方单项命令，添加 `--resume` 和最后完成的 v13 文件，再追加路径与设备覆盖。

### 结果判读

本机 seed 1 实测，从三套本地 v12 的 Session 0 检查点恢复，重新计算初始读出并训练所有真实增量轮。表中 Novel 按全部增量测试图像加权。CIFAR100 还需要在保持 S0 的前提下净增 443 张正确预测。

| 数据集 | S0 | Final | AA | PD | 末轮 Base | 末轮 Novel |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR100 | 90.92 | 77.49 | 83.277 | 13.43 | 88.75 | 60.60 |
| MiniImageNet | 97.38 | 92.52 | 94.334 | 4.86 | 96.28 | 86.88 |
| CUB200 | 88.16 | 79.82 | 81.980 | 8.34 | 86.87 | 72.93 |

| 日志字段 | 含义 |
|---|---|
| [FOMAML] | fixed_base_classes 为全体 Base 类数，query_acc 为外层训练批次精度 |
| [Global-Training] | 当前训练的类别数、视图数和原图排除策略，仅在触发训练时出现 |
| [Prototype-Competition] | base_only_acc 为基类内部精度，base_to_incremental、new_to_base、new_to_prior_incremental 为相应的误分数 |
| [Paired][v13]、[Paired-PD][v13] | 实测曲线、AA、PD、最终基类和按图像加权的增量类准确率 |
| [Admission-Competition] | 每个候选通过特征检查后，比较加入前后的新类交叉熵、新类正确数、历史锚点正确数 |
| [Visual-Calibration] | 校准前后训练交叉熵、正确数、受保护锚点数、是否实际写入新方向 |
| [Replay][v11]、[Replay][v12]、[Replay][v13] | 同一套 v11 编码器上复现旧曲线并对比原型校准收益 |
| [Paired][v11] | 完整训练中，用当前编码器和未校准的评分行得到的对照，不能当成历史 v11 实验 |
| [Archived-v11] | 与历史三份完整 v11 日志相比，末轮总精度、基类精度和 PD 的变化，PD 差值为负表示下降 |
| [V13-Goals] | 只在完整训练结束后报告目标差距和基类退化，独立于 CUB 的旧基线对照 |

CIFAR100 要求初始精度至少 90.80、最终至少 81.80、PD 至多 9。MiniImageNet 对应 97.37、92.37、5。CUB200 保持近期 S0 至少 87.57，同时要求 v8 的 Final 至少 77.65、AA 至少 80.26、PD 至多 9.71。末轮 Base 另按 88.45、95.67、84.95 检查。即便 PD 达标也要检查基类退化。上述比较都不参与训练、分类或选模。

同编码器对照只用于诊断，分数不融合，评估标签不参与训练、原型选择或扩展。常规 Novel 指标对各增量任务等权平均，AA 为各轮准确率的算术平均。设初始准确率为 A0、最终基类准确率为 B、全部增量类按图像加权的准确率为 N，最终增量图像占比为 w，则 PD = (A0 − B) + w(B − N)。先核对初始准确率，再比较各轮的新类、历史类和总准确率。运行 python -m unittest discover -s tests 检查配置、生命周期和评分。
