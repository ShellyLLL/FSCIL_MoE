# Prototype-Calibrated Dynamic MoE for FSCIL

PC-MoE uses three modules and one global visual cosine classifier.

## 1. Dynamic mixed-expert visual representation

CLIP ViT-B/16 stays frozen. Blocks B8–B11 each start with four residual bottleneck experts, a CLS-based softmax router, and a reconstruction descriptor (RD) per expert. The router weights the residuals of all active experts.

Base training combines visual cross-entropy against frozen-reference visual centers, semantic cross-entropy against frozen CLIP class-name text prototypes, and an off-diagonal visual similarity preservation loss. The semantic and geometry weights default to 0.5 and 1.0. Existing load balance and profile-specific Base routing and feature-preservation losses still apply.

## 2. RD-guided expansion and continual adaptation

Each Session processes B8 through B11 in order. For each class and historical expert, take the median standardized RD error over the class's Support images. The minimum of these medians measures how well one historical expert covers the class. If the highest class score exceeds the Base threshold, train one candidate expert at the block. The next block measures novelty after the previous block's decision.

The nearest historical expert supplies the migration structure and RD anchor. FOMAML supplies the layer-specific expert initialization. The runner first trains the new RD with reconstruction loss, then updates the new expert and router column with the Session classification, historical anchor classification, feature and routing preservation, and configured regularizers. Existing parameters stay frozen. Reused blocks receive zero updates.

The PC-MoE profiles use `RD_CALIBRATION_FOLDS: 0`. RD fitting and error standardization use disjoint sources from the Base training pool. The fixed threshold is the `RD_QUANTILE` quantile of class scores on the separately reserved Base Support images. The CUB200, CIFAR100 and MiniImageNet profiles use five images per class for both threshold calibration and incremental detection. The quantile applies to each class, so the chance of any proposal depends on the number of classes in a Session. Incremental training excludes the query image source from its prototype graph. `[Expert-Admission]` records whether a proposal preserves historical visual alignment and anchor classification and improves the leave-one-source-out margin on triggering Support. FOMAML uses disjoint Base Support and Query sets.

After RD fitting, the runner initializes only the new router column towards the configured activation target on triggering classes. The adjustment cannot increase its logit on any replayed historical anchor at initialization. It is skipped when the triggering mean does not clear the historical boundary or the target is already met. During optimization the target remains soft. See `[Activation]` and `[Route-Separation]` for the resulting weights.

## 3. Semantic relation transfer and global classification

FOMAML uses class centers from the Base training partition. Once its templates are frozen, the runner pools all Base training images, including the images reserved for Base Support and Query. It estimates a single visual metric from within-class covariance $\Sigma$. Whitening uses $\frac{1}{2}\Sigma + \frac{1}{2}\frac{\operatorname{tr}(\Sigma)}{d}I$ to limit sensitivity to small eigenvalues. The metric applies to image features and class centers throughout deployment. Support and evaluation pool a canonical view and its horizontal flip in the two-view profiles.

The runner fits $W_v$ by classifying labeled Base training embeddings in the shared metric. The default fit uses 10 epochs at learning rate 0.001. When an expert is trained in a later Session, its classification loss uses the same visual metric and graph-transformed prototype bank as deployment.

After all decisions and updates in an incremental Session, the runner freezes the final encoder and extracts the complete Support set again. Every new class gets a raw visual center, including in Sessions where all blocks reuse experts. With two-view pooling, a canonical image and its horizontal flip still count as one source.

Let $P$ be the unit visual centers, $\bar P$ their row mean and $T$ the normalized class-name text embeddings of the same seen classes. The signed residual graph removes the common visual component before propagation. The shared $W_v$ starts at zero, so the initial classifier uses the original centers.

$$
\widetilde A = TT^\top + I, \quad G=D^{-1/2}\widetilde A D^{-1/2}, \quad
\Delta = \operatorname{normalize}_{\rm row}(G(P-\bar P)) W_v, \quad
U_i=P_i+\frac{\Delta_i}{\max(1,10\lVert\Delta_i\rVert_2)}.
$$

$D$ contains the row sums of $\widetilde A$. A signed cosine row with degree at or below 0.000001 uses its absolute edge weights for the degree. The graph is rebuilt from raw visual centers after each Session. Queries and graph-calibrated centers share the same normalized visual space. Prediction uses the cosine similarity between the image embedding and every seen class row in $U$.

The correction has norm at most 0.1 in the original space. The runner also rescales each correction to at most 5% of its prototype's whitened norm, bounding the rotation in the scoring space by 2.87 degrees. Historical rows of $P$ stay fixed at creation. Rows of $U$ can change as new classes join the graph. The graph and Base semantic classification use CLIP class-name prompts. Description embeddings can group classes for the Base routing loss. Inference uses only visual scores.

Base classifier fitting uses the full-data classification objective alongside a five-shot objective. The latter scores the existing Base Query images against a mixed bank of full-data and five-shot visual centers and balances the two groups in the loss. The graph weights and bounded gains of the shared visual metric are learned together. Session 0 uses all Base training images for the deployed centers.

## Run PC-MoE

From the repository root, run each dataset with its own Support manifest and checkpoint directory. The CUB200 profile trains Base from CLIP and expects `data/CUB_200_2011/CUB_200_2011/images.txt` alongside the images directory. CIFAR100 expects `data/CIFAR_100/cifar-100-python`. MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Use `--resume` with a checkpoint from the same relation-transfer profile. Archived CUB200 BiMC experiments use `configs/trainers/pcdmoe_cub200_bimc.yaml` and their own checkpoint policy.

To upgrade a matching version 1, 2 or 3 **Session 0** checkpoint, use the command below. It reuses the frozen encoder, RDs and FOMAML templates, recalculates thresholds, fits the visual metric and graph, and evaluates Session 0 again. Earlier incremental Sessions must be replayed with the updated expansion policy. The CUB profile writes to `checkpoints/pcmoe_cub200_relation_v4`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v3/session_00.pth
```

The `[Timing]` log breaks down each Session, including evaluation and checkpoint writing. The two Base streams share B0–B7. Incremental adaptation caches just the deterministic Support prefix for repeated prototype construction. It reruns B8–B11 with current experts at each step and re-encodes the full Support after freezing. Reuse decisions share a single RD scan until a block changes.

With checkpointing enabled, each invocation writes a timestamped `train_*.log` in the checkpoint directory. `[Relation-Eval]` reports original-space cosine accuracy, shared-metric accuracy and graph accuracy on identical image features. Graph scores in the shared metric determine predictions. Test labels serve exclusively for reporting. The CUB200 5-shot profile compares Current with the supplied Session baselines, final AA with 80.12909% and final PD with 11.54 points. `[Task-Delta]` reports each task's difference from its reference in percentage points.
