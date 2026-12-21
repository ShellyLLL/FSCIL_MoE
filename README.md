# PC-MoE · 少样本类增量学习

PC-MoE 在冻结的 CLIP ViT-B/16 上学习残差专家。每轮先按层检测并完成专家适应，再用冻结编码器重提该轮支持图像，最后在全部已见类别上执行一次视觉原型分类。整轮复用专家时同样建立新类原型。

[论文方法、公式与贡献边界](docs/PC-MoE-method.md) 是三个正式配置共用的数学定义。

| 方法位置 | 实现位置 | 关键行为 |
|---|---|---|
| 3.1 视觉表征 | models/clip/model.py、models/pcdmoe.py | B8–B11 全专家软路由，视觉与语义监督，视觉几何保持 |
| 3.2 持续适应 | engine/engine.py、models/pcdmoe.py | 逐专家计算类内中位数，再取专家最小值。RD、FOMAML、独立训练与历史准入 |
| 3.3 原型校准 | models/bimc.py、models/pcdmoe.py、models/prototype_statistics.py | 统一多尺度投影、类内白化、语义关系图及五样本校正 |
| 3.4 全局分类 | Runner._deployment_classifier、Runner.inference_task_bilevel | 共享视觉度量，统一余弦分类 |

## 统一读出

v11 让三个数据集共享训练目标与推理公式。FOMAML 只在固定的全 Base 分类器上使用两批原图互斥的训练样本。类别集合固定，内外循环都不替换任何原型。RD 按层检测，训练时只更新被触发的新增专家与对应路由列，保留历史准入检查。

新增专家的当前样本监督和部署都用四视图。224 像素原图和恢复原尺寸的 160 像素中心裁剪各取原方向与水平翻转，归一化后求和再归一化。每张原图仅计一次。每次更新前重新计算该轮特征。对每张训练原图，排除其全部视图，连同其他当前类别收到的图消息一起重算。历史锚点增加正确类间隔保持约束。

Base 的全部类均值、类内残差和文本相似度共同决定视觉先验。新类按真实原图数量和预测方差估计视觉节点，参加全体已见类的语义图传播。只新增本轮评分中心，历史行保持固定。文本用于训练和原型构建。最终按统一视觉余弦分数分类，不拟合 v10 的逐轮竞争尺度。

## 运行

从仓库根目录运行。使用与设备匹配的 PyTorch 及 torchvision，并安装 numpy、scipy、scikit-learn、yacs、tqdm、ftfy、regex、Pillow、packaging。首次加载需提供 CLIP ViT-B/16 权重或允许程序下载。

| 数据集 | Base 类别 | 增量协议 | DATASET.ROOT 下的路径 | 检查点目录（在 checkpoints 下） |
|---|---:|---|---|---|
| CUB200 | 100 | 10 轮 × 10 类 × 5 张 | CUB_200_2011/images.txt | pcmoe_cub200_relation_v11 |
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_relation_v11 |
| MiniImageNet | 60 | 8 轮 × 5 类 × 5 张 | miniimagenet/images 和 miniimagenet/split 下的 train.csv、test.csv | pcmoe_miniimagenet_relation_v11 |

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
~~~

配置从低到高依次为 main.extend_cfg 默认值、数据集 YAML、同目录下由 _BASE_ 指定的 pcdmoe.yaml、各数据集训练配置及命令行覆盖。数据集路径在 configs/datasets 下维护。可在命令末尾追加 `DATASET.ROOT /path/to/root DEVICE.GPU_ID '0;'`。CUB200 保留原 GPU 编号和验收基线。正式方法配置集中在 configs/trainers/pcdmoe.yaml。

同一实验始终沿用相同的支持集清单、标签顺序和类别描述。MiniImageNet 的标准 WNID 使用固定映射，其他标签按训练 CSV 首次出现顺序编号，测试 CSV 复用该映射。若图像顺序或类别映射改变，需要重新生成独立的清单与检查点。

## 检查点与评估

复用 v10 回放所用的三份 v9 Base，按 CIFAR100、MiniImageNet、CUB200 顺序重训增量阶段。两个参数为公共数据目录和 GPU 编号。

~~~sh
bash scripts/train_v11.sh /data/lx/fscil/data 0
~~~

- 默认读取各数据集的 `checkpoints/pcmoe_DATASET_relation_v9/session_00.pth`。保留 Base 编码器、RD 与评分中心，更新统计量，丢弃旧模板，使用 Base 训练图像重新训练 FOMAML。查看 [Base-Templates] 和 [Base-Check]。脚本拒绝覆盖已有 v11 检查点。
- 没有旧检查点时，可在命令末尾加 `scratch`，或直接运行上面的单项训练命令。单项迁移时在配置参数后添加 `--resume` 和对应的 v9 或 v10 Base 文件。原版本的增量文件不能跨版本续训。
- v11 中断后，对应单项命令可追加 `--resume` 和最后完成的 v11 检查点，再追加路径与设备覆盖。历史脚本 scripts/replay_v9.sh 只用于冻结编码器对照 v9 与 v10，无法验证 v11 的训练改动。

### 结果判读

| 日志字段 | 含义 |
|---|---|
| [FOMAML] | fixed_base_classes 为全体 Base 类数，query_acc 为外层训练批次精度 |
| [Global-Training] | 当前训练的类别数、视图数和原图排除策略，仅在触发训练时出现 |
| [Prototype-Competition] | base_only_acc 为基类内部精度，base_to_incremental、new_to_base、new_to_prior_incremental 为相应的误分数 |
| [Paired][v11]、[Paired-PD][v11] | 实测曲线、AA、PD、最终基类和按图像加权的增量类准确率 |
| [V11-Goals] | 只在完整训练结束后报告目标差距和基类退化，独立于 CUB 的旧基线对照 |

CIFAR100 要求初始精度至少 90.80、最终至少 81.80、PD 至多 9。MiniImageNet 对应 97.37、92.37、5。CUB200 对照历史完整 v8 最终精度 77.65。同轮另报最终基类精度相对 CIFAR100、MiniImageNet 的 v9 和 CUB200 的 v8 的变化。即便 PD 达标也要检查基类退化。上述比较都不参与训练、分类或选模。

同编码器对照只用于诊断，分数不融合，评估标签不参与训练、原型选择或扩展。常规 Novel 指标对各增量任务等权平均，AA 为各轮准确率的算术平均。设初始准确率为 A0、最终基类准确率为 B、全部增量类按图像加权的准确率为 N，最终增量图像占比为 w，则 PD = (A0 − B) + w(B − N)。先核对初始准确率，再比较各轮的新类、历史类和总准确率。运行 python -m unittest discover -s tests 检查配置、生命周期和评分。
