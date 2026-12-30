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

三个数据集保留同一套 CLIP ViT-B/16 残差 MoE、训练目标、RD 扩展和全局视觉余弦分类。部署将四视图 MoE 表征与冻结参考表征拼接。参考分量通过全 Base 训练图像白化，按原图数量、类内和类间散度引入同一参考编码器的文本先验。每轮只写入新类的联合原型，测试不计算文本分数。

- CUB200 和 MiniImageNet 固定使用 v13。参考分量来自共享视觉前缀的原始 CLIP 四视图，MoE 分量的能量取其在 Base 中心张成空间内的投影能量。
- CIFAR100 使用 v14。参考分量来自冻结的 [SigLIP2 So400m/14](https://huggingface.co/google/siglip2-so400m-patch14-224/tree/78e403963a4f6a3640d07803284752326fdf4edf)，使用原方向和水平翻转。MoE 分量的能量取其在最近 Base 中心正射线上的投影能量。额外编码器改变了预训练资源和推理成本。

仅 CIFAR100 需要额外安装 `python -m pip install transformers==4.51.3 sentencepiece==0.2.0`。首次运行自动下载固定版本（权重约 4.54 GB），离线时将该版本的配置、分词器和 model.safetensors 放在 `checkpoints/siglip2-so400m-patch14-224/`。参考模型不随训练检查点保存，恢复时需保留同一版本。

已有 v12 或 v13 的 CIFAR100 权重可从 S0 迁移。保留原编码器、专家、RD 和全 Base 模板，重新计算 S0 并训练所有增量轮。旧目录保持不变。

~~~sh
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml --resume checkpoints/pcmoe_cifar100_relation_v13/session_00.pth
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
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_relation_v14 |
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
- 无旧检查点时可选 `scratch` 重训 Base。脚本拒绝覆盖目标目录的已有检查点。续跑使用上方单项命令，添加 `--resume` 和当前版本最后完成的检查点。

### 结果判读

本机 seed 1 实测。v13 由原 v12 的 Session 0 恢复。CIFAR100 v14 从 v13 的 Session 0 恢复，重新计算 S0 并按原清单依次训练 8 轮真实增量。其余两套数据集保留 v13 实测结果。表中 Novel 按全部增量测试图像加权。

| 数据集 | S0 | Final | AA | PD | 末轮 Base | 末轮 Novel |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR100 v14 | 93.55 | 86.54 | 89.471 | 7.01 | 92.02 | 78.33 |
| CIFAR100 v13 | 90.92 | 77.49 | 83.277 | 13.43 | 88.75 | 60.60 |
| MiniImageNet | 97.38 | 92.52 | 94.334 | 4.86 | 96.28 | 86.88 |
| CUB200 | 88.16 | 79.82 | 81.980 | 8.34 | 86.87 | 72.93 |

CIFAR100 v14 实测 S0–S8 为 `93.55, 91.85, 90.79, 89.17, 89.00, 88.20, 88.16, 87.98, 86.54`。末轮共答对 8654/10000，较 v13 增加 905 张，其中基类增加 196 张，增量类增加 709 张。RD 在 S1 为 B11 增加一个专家，在 S2 为 B8–B11 各增加一个，末轮专家数为 5、5、5、6。

**CIFAR100 冻结检查点诊断**。下表固定同一套已保存的逐轮 MoE 特征及真实训练图像，比较参考编码器与投影方式。CLIP 参考使用四视图，SigLIP2 参考使用双视图。换用更强的预训练参考贡献了主要增益。在相同 SigLIP2 参考下，最近基类投影再提升 1.65 个百分点。缓存诊断与完整重跑末轮相差 1 张，正式结果以上表为准。

| 参考特征 | 投影 | S0 | Final | 末轮 Base | 末轮 Novel |
|---|---|---:|---:|---:|---:|
| CLIP | 基类子空间 | 90.92 | 77.50 | 88.77 | 60.60 |
| CLIP | 最近基类 | 90.52 | 78.03 | 88.28 | 62.65 |
| SigLIP2 | 基类子空间 | 93.08 | 84.88 | 91.57 | 74.85 |
| SigLIP2 | 最近基类 | 93.55 | 86.53 | 92.02 | 78.30 |

在同一缓存上只保留 SigLIP2 参考原型时，末轮为 86.14%（Base 90.20%，Novel 80.05%）。联合 MoE 后基类多答对 109 张，增量类少答对 70 张，净增 39 张。

| 日志字段 | 含义 |
|---|---|
| [FOMAML] | fixed_base_classes 为全体 Base 类数，query_acc 为外层训练批次精度 |
| [Global-Training] | 当前训练的类别数、视图数和原图排除策略，仅在触发训练时出现 |
| [Prototype-Competition] | base_only_acc 为基类内部精度，base_to_incremental、new_to_base、new_to_prior_incremental 为相应的误分数 |
| [Paired]、[Paired-PD] | 实测曲线、AA、PD、最终基类和按图像加权的增量类准确率，按部署版本区分 |
| [Admission-Competition] | 每个候选通过特征检查后，比较加入前后的新类交叉熵、新类正确数、历史锚点正确数 |
| [Visual-Calibration] | 校准前后训练交叉熵、正确数、受保护锚点数、是否实际写入新方向 |
| [Replay] | 同一套 v11 编码器上复现旧曲线并对比读出差异 |
| [Paired][v11] | 完整训练中，用当前编码器和未校准的评分行得到的对照，不能当成历史 v11 实验 |
| [Archived-v11] | 与历史三份完整 v11 日志相比，末轮总精度、基类精度和 PD 的变化，PD 差值为负表示下降 |
| [V13-Goals]、[V14-Goals] | 只在完整训练结束后报告目标差距和基类退化 |

CIFAR100 v14 要求 S0 至少 90.92、Final 至少为实际 S0 减 9、末轮 Base 至少 88.75。MiniImageNet 要求 S0 至少 97.37、Final 至少 92.37、PD 至多 5、末轮 Base 至少 95.67。CUB200 保持 S0 至少 87.57，同时要求 v8 的 Final 至少 77.65、AA 至少 80.26、PD 至多 9.71，末轮 Base 至少 84.95。上述比较仅用于验收。

同编码器对照只用于诊断，分数不融合，评估标签不参与训练、原型选择或扩展。常规 Novel 指标对各增量任务等权平均，AA 为各轮准确率的算术平均。设初始准确率为 A0、最终基类准确率为 B、全部增量类按图像加权的准确率为 N，最终增量图像占比为 w，则 PD = (A0 − B) + w(B − N)。先核对初始准确率，再比较各轮的新类、历史类和总准确率。运行 python -m unittest discover -s tests 检查配置、生命周期和评分。
