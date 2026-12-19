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

v10 对三个数据集使用同一个训练配置和推理公式。Base 专家以学习率 1e-4 训练，保留视觉分类、图文语义分类、几何保持和负载均衡。RD 逐层触发后，新专家和路由列也接受已见类的图文监督。历史准入仍检查视觉和路由保持。FOMAML 模板、历史专家与 RD 在增量期固定。

训练库用两种朝向，部署库用两种朝向和两个尺度。部署时将 224 像素原图和 160 像素中心裁剪恢复到同一尺寸，各取原方向和水平翻转。每个视图单独归一化，四向量相加后再归一化。支持图与查询图共用 BiMC.visual_readout，每张原图只计一次。

Base 使用统一 v7 的共享视觉度量、公共方向和图中心。之后每轮用 Base 统计量和文本关系估计新类节点，在全体已见类上建图，只校准当前新增的分类中心。历史评分中心保留写入时的坐标。v10 仅在增量部署时学习一个共享尺度，调整这些坐标中与 Base 原型空间正交的分量。图像和原型共用该变换。固定编码器时基类内部的排序保持不变，基类和新类的竞争仍可能改变最终基类准确率。

当前 Support 和历史锚点按类别等权。训练正类原型排除当前原图的全部视图，同时比较基类和增量类中各自最强的错误类别。历史增量类每个锚点额外保存两条向量，用于后续轮次的度量学习。推理对全部已见类统一进行视觉余弦分类。

## 运行

从仓库根目录运行。使用与设备匹配的 PyTorch 及 torchvision，并安装 numpy、scipy、scikit-learn、yacs、tqdm、ftfy、regex、Pillow、packaging。首次加载需提供 CLIP ViT-B/16 权重或允许程序下载。

| 数据集 | Base 类别 | 增量协议 | DATASET.ROOT 下的路径 | 检查点目录（在 checkpoints 下） |
|---|---:|---|---|---|
| CUB200 | 100 | 10 轮 × 10 类 × 5 张 | CUB_200_2011/images.txt | pcmoe_cub200_relation_v10 |
| CIFAR100 | 60 | 8 轮 × 5 类 × 5 张 | cifar-100-python/train | pcmoe_cifar100_relation_v10 |
| MiniImageNet | 60 | 8 轮 × 5 类 × 5 张 | miniimagenet/images 和 miniimagenet/split 下的 train.csv、test.csv | pcmoe_miniimagenet_relation_v10 |

~~~sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
~~~

配置从低到高依次为 main.extend_cfg 默认值、数据集 YAML、同目录下由 _BASE_ 指定的 pcdmoe.yaml、各数据集训练配置及命令行覆盖。数据集路径在 configs/datasets 下维护。可在命令末尾追加 `DATASET.ROOT /path/to/root DEVICE.GPU_ID '0;'`。CUB200 保留原 GPU 编号和验收基线。正式方法配置集中在 configs/trainers/pcdmoe.yaml。

同一实验始终沿用相同的支持集清单、标签顺序和类别描述。MiniImageNet 的标准 WNID 使用固定映射，其他标签按训练 CSV 首次出现顺序编号，测试 CSV 复用该映射。若图像顺序或类别映射改变，需要重新生成独立的清单与检查点。

## 检查点与评估

已有 v9 各轮检查点时，可在单张 GPU 上顺序回放三个数据集。命令的两个参数分别指定公共数据目录和 GPU 编号。各轮使用已保存的编码器与原型，重读当轮增量 Support 来学习共享尺度。不重新训练专家，不覆盖原检查点。新日志写入各自的 v10 目录。

~~~sh
bash scripts/replay_v9.sh /data/lx/fscil/data 0
~~~

单独回放时，在对应训练命令后添加 `--replay_v9 checkpoints/pcmoe_cifar100_relation_v9` 并替换数据集名。先核对 [Frozen-v9] 的 saved 和 reproduced，再看 [Replay] 和 [Replay-PD]。如需保存新模型，从 v9 的 session_00.pth 使用 --resume 开始。v9 的增量检查点缺少拟合共享尺度的历史训练行，不能直接用于跨版本续训。

希望复现统一清理版 v7 的初始精度时，使用同一次训练的多尺度 session_00.pth、相同的支持清单和预处理。下列命令按各自数据集独立运行。保留原专家、RD、模板、Base 视觉方向、度量和图权重，重读 Base 训练图像以恢复均值长度并估计新类需要的统计量。程序重新评估 Session 0，再训练增量阶段。

~~~sh
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml --resume checkpoints/pcmoe_cifar100_multiscale/session_00.pth DATASET.ROOT /data/lx/fscil/data/CIFAR_100
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml --resume checkpoints/pcmoe_miniimagenet_multiscale/session_00.pth DATASET.ROOT /data/lx/fscil/data
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v7/session_00.pth DATASET.ROOT /data/lx/fscil/data/CUB_200_2011
~~~

- 查看 [Base-Check] 的 saved、rescored 和 delta_pp。若结果不同，先检查源版本、清单、预处理和精度设置。结果使用实测值。切换 v8 或从头训练得到的编码器，无法保证复现旧 v7 的准确率。
- 迁移 v8 也只能使用 session_00.pth，方向按统一 v7 公式重新计算。v10 增量文件支持按原配置续训。保持新旧输出目录不同，只加载可信检查点。
- 如需只读对照，将上例中的 --resume 及文件名换为 --replay_v7 和包含各轮 v7 检查点的目录。回放保留历史编码器，不能验证新增专家的语义训练效果。--replay_v5 仍需配合 --resume 指定 Base 文件。

### 结果判读

| 日志字段 | 含义 |
|---|---|
| semantic_ce | RD 触发后新增专家训练所用的语义分类损失 |
| [Competition-Metric] | training_sources 统计训练原图数量，scale 是视觉正交分量的共享倍率 |
| [Prototype-Competition] | base_only_acc 为仅在基类内分类的准确率。base_to_incremental、new_to_base、new_to_prior_incremental 分别统计基类流向增量类、本轮新类流向基类和流向此前增量类的数量 |
| [Relation-Eval] | v9_acc、v10_acc 分别记录同编码器对照和部署结果。gained_vs_v9_by_task 与 lost_vs_v9_by_task 分别计数每批新增答对和新增答错的图像 |
| [Paired-PD]、[Replay-PD] | final_base 为最终的基类准确率，final_incremental_micro 按图像数量统计全部增量类准确率 |

同编码器对照只用于诊断，分数不融合，评估标签不参与训练、原型选择或扩展。常规 Novel 指标对各增量任务等权平均，AA 为各轮准确率的算术平均。设初始准确率为 A0、最终基类准确率为 B、全部增量类按图像加权的准确率为 N，最终增量图像占比为 w，则 PD = (A0 − B) + w(B − N)。先核对初始准确率，再比较各轮的新类、历史类和总准确率。运行 python -m unittest discover -s tests 检查配置、生命周期和评分。
