# Prototype-Calibrated Dynamic MoE for FSCIL

PC-MoE uses three modules and one global visual cosine classifier.

## 1. Dynamic mixed-expert visual representation

CLIP ViT-B/16 stays frozen. Blocks B8–B11 each start with four residual bottleneck experts, a CLS-based softmax router, and a reconstruction descriptor (RD) per expert. The router weights the residuals of all active experts.

Base training combines visual cross-entropy against frozen-reference visual centers, semantic cross-entropy against frozen CLIP class-name text prototypes, and an off-diagonal visual similarity preservation loss. The semantic and geometry weights default to 0.5 and 1.0. Existing load balance and profile-specific Base routing and feature-preservation losses still apply.

## 2. RD-guided expansion and continual adaptation

Each Session processes B8 through B11 in order. At each block, take the minimum standardized RD error across historical experts for each Support source, the median within each class, and the maximum across classes. A score above the fixed Base-derived threshold adds one expert to the block. The next block measures novelty using the features produced by the already processed blocks.

The nearest historical expert supplies the migration structure and RD anchor. FOMAML supplies the layer-specific expert initialization. The runner first trains the new RD with reconstruction loss, then updates the new expert and router column with the Session classification, historical anchor classification, feature and routing preservation, and configured regularizers. Existing parameters stay frozen. Reused blocks receive zero updates.

Base Support/Query partitions still supply source-disjoint data for RD threshold validation and FOMAML.

## 3. Semantic relation transfer and global classification

After Base MoE training, the runner forms Base visual centers from Base training images and learns a single visual relation matrix $W_v$ through cosine classification of those images. The default fit uses 10 epochs at learning rate 0.001. The runner stores $W_v$ with the Base task state and reuses it in later Sessions.

After all decisions and updates in an incremental Session, the runner freezes the final encoder and extracts the complete Support set again. Every new class gets a raw visual center, including in Sessions where all blocks reuse experts. With two-view pooling, a canonical image and its horizontal flip still count as one source.

Given the raw visual centers $P$ and normalized class-name text embeddings $T$ for the same seen classes, graph transfer computes

$$
A = TT^\top, \qquad
\widetilde A = A + I, \qquad
U = \operatorname{ReLU}(D^{-1/2}\widetilde A D^{-1/2}PW_v).
$$

$D$ contains the row sums of $\widetilde A$. A signed cosine row with degree at or below 0.000001 uses its absolute edge weights for the degree. The graph is rebuilt from raw visual centers after each Session. Queries and graph-calibrated centers share the same normalized visual space. Prediction uses the cosine similarity between the image embedding and every seen class row in $U$.

## Run PC-MoE

From the repository root, run each dataset with its own Support manifest and checkpoint directory. The CUB200 profile trains Base from CLIP and expects the dataset under `data/CUB_200_2011`. CIFAR100 expects `data/CIFAR_100/cifar-100-python`. MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Use `--resume` with a checkpoint from the same relation-transfer profile. Archived CUB200 BiMC experiments use `configs/trainers/pcdmoe_cub200_bimc.yaml` and their own checkpoint policy.

The CUB200 profile reports Current, AA, and PD against the configured reference values. Current is the Session accuracy, AA averages completed Session accuracies, and PD is the difference between Session 0 and Current.
