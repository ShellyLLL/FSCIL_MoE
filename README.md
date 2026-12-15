# Prototype-Calibrated Dynamic MoE for FSCIL

PC-MoE uses three modules and one global visual cosine classifier.

## 1. Dynamic mixed-expert visual representation

CLIP ViT-B/16 stays frozen. Blocks B8–B11 each start with four residual bottleneck experts, a CLS-based softmax router, and a reconstruction descriptor (RD) per expert. The router weights the residuals of all active experts.

Base training combines visual cross-entropy against frozen-reference visual centers, semantic cross-entropy against frozen CLIP class-name text prototypes, and an off-diagonal visual similarity preservation loss. The semantic and geometry weights default to 0.5 and 1.0. Existing load balance and profile-specific Base routing and feature-preservation losses still apply.

## 2. RD-guided expansion and continual adaptation

Each Session processes B8 through B11 in order. At each block, take the minimum standardized RD error across historical experts for each Support source, the median within each class, and the maximum across classes. A score above the fixed Base-derived threshold adds one expert to the block. The next block measures novelty using the features produced by the already processed blocks.

The nearest historical expert supplies the migration structure and RD anchor. FOMAML supplies the layer-specific expert initialization. The runner first trains the new RD with reconstruction loss, then updates the new expert and router column with the Session classification, historical anchor classification, feature and routing preservation, and configured regularizers. Existing parameters stay frozen. Reused blocks receive zero updates.

The PC-MoE profiles use `RD_CALIBRATION_FOLDS: 0`. Within the Base training pool, RD fitting, error standardization and threshold validation use disjoint source IDs. Each block computes one median per held-out Base class from its per-source minimum RD scores. For a Session with $K$ new classes, the fixed threshold is the empirical quantile $q^{1/K}$ of those medians, where $q$ is `RD_QUANTILE`. This approximates the quantile of the maximum under independent classes. CUB uses three threshold images per Base class and five Support images per novel class, so the actual trigger rate can vary. Compare `session_score` with `threshold` in the expansion log. The sample maximum `max_best_z` is diagnostic only. FOMAML uses separate Base Support and Query images.

After RD fitting, the runner initializes only the new router column towards the configured activation target on triggering classes. The adjustment cannot increase its logit on any replayed historical anchor at initialization. It is skipped when the triggering mean does not clear the historical boundary or the target is already met. During optimization the target remains soft. See `[Activation]` and `[Route-Separation]` for the resulting weights.

## 3. Semantic relation transfer and global classification

After Base MoE training, the runner forms Base visual centers from Base training images and learns a single visual relation matrix $W_v$ through cosine classification of those images. The default fit uses 10 epochs at learning rate 0.001. The runner stores $W_v$ with the Base task state and reuses it in later Sessions.

After all decisions and updates in an incremental Session, the runner freezes the final encoder and extracts the complete Support set again. Every new class gets a raw visual center, including in Sessions where all blocks reuse experts. With two-view pooling, a canonical image and its horizontal flip still count as one source.

Let $P$ be the unit visual centers, $\bar P$ their row mean and $T$ the normalized class-name text embeddings of the same seen classes. Version 2 uses a signed residual graph convolution. Centering removes the common visual component before propagation. The shared $W_v$ starts at zero, so the initial classifier uses the original centers.

$$
\widetilde A = TT^\top + I, \quad G=D^{-1/2}\widetilde A D^{-1/2}, \quad
\Delta = \operatorname{normalize}_{\rm row}(G(P-\bar P)) W_v, \quad
U_i=P_i+\frac{\Delta_i}{\max(1,10\lVert\Delta_i\rVert_2)}.
$$

$D$ contains the row sums of $\widetilde A$. A signed cosine row with degree at or below 0.000001 uses its absolute edge weights for the degree. The graph is rebuilt from raw visual centers after each Session. Queries and graph-calibrated centers share the same normalized visual space. Prediction uses the cosine similarity between the image embedding and every seen class row in $U$.

The correction has norm at most 0.1, bounding the rotation of each raw prototype by 5.74 degrees. Historical rows of $P$ stay fixed at creation. Rows of $U$ can change as new classes join the graph. The graph and Base semantic classification use CLIP class-name prompts. Description embeddings can group classes for the Base routing loss. Inference uses only visual scores.

## Run PC-MoE

From the repository root, run each dataset with its own Support manifest and checkpoint directory. The CUB200 profile trains Base from CLIP and expects `data/CUB_200_2011/CUB_200_2011/images.txt` alongside the images directory. CIFAR100 expects `data/CIFAR_100/cifar-100-python`. MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Use `--resume` with a checkpoint from the same relation-transfer profile. Archived CUB200 BiMC experiments use `configs/trainers/pcdmoe_cub200_bimc.yaml` and their own checkpoint policy.

To upgrade a matching version 1 **Session 0** checkpoint, use the command below. It reuses the frozen encoder, RDs and FOMAML templates, recalculates thresholds, fits the residual graph on Base training data and evaluates Session 0 again. Later version 1 checkpoints already contain earlier expansion decisions. Use a separate output directory to preserve the original run. The CUB profile defaults to `checkpoints/pcmoe_cub200_relation_v2`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation/session_00.pth --end_session 1
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v2/session_01.pth
```

The `[Timing]` log breaks down each Session, including evaluation and checkpoint writing. The two Base streams share B0–B7. Incremental adaptation caches just the deterministic Support prefix for repeated prototype construction. It reruns B8–B11 with current experts at each step and re-encodes the full Support after freezing. Reuse decisions share a single RD scan until a block changes.

With checkpointing enabled, each invocation writes a timestamped `train_*.log` in the checkpoint directory. `[Relation-Eval]` compares raw and graph accuracy on identical image features and records the mean cosine between distinct centers. Only graph scores determine predictions. Test labels serve exclusively for reporting. The CUB200 5-shot profile compares Current with the supplied Session baselines, final AA with 80.12909% and final PD with 11.54 points. `[Task-Delta]` reports each task's difference from its reference in percentage points.
