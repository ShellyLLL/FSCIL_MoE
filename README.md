# Prototype-Calibrated Dynamic MoE for FSCIL

PC-MoE uses three modules and one global visual cosine classifier.

## 1. Dynamic mixed-expert visual representation

CLIP ViT-B/16 stays frozen. Blocks B8–B11 each start with four residual bottleneck experts, a CLS-based softmax router, and a reconstruction descriptor (RD) per expert. The router weights the residuals of all active experts.

Base training combines visual cross-entropy against frozen-reference visual centers, semantic cross-entropy against frozen CLIP class-name text prototypes, and an off-diagonal visual similarity preservation loss. The semantic and geometry weights default to 0.5 and 1.0. Existing load balance and profile-specific Base routing and feature-preservation losses still apply.

## 2. RD-guided expansion and continual adaptation

Each Session processes B8 through B11 in order. For each class and historical expert, take the median standardized RD error over the class's Support images. The minimum of these medians measures how well one historical expert covers the class. If the highest class score exceeds the Base threshold, train one candidate expert at the block. The next block measures novelty after the previous block's decision.

The nearest historical expert supplies the migration structure and RD anchor. FOMAML supplies the layer-specific expert initialization. The runner first trains the new RD with reconstruction loss, then updates the new expert and router column with the Session classification, historical anchor classification, feature and routing preservation, and configured regularizers. Existing parameters stay frozen. Reused blocks receive zero updates.

The PC-MoE profiles use `RD_CALIBRATION_FOLDS: 0`. RD fitting and error standardization use disjoint sources from the Base training pool. The fixed threshold is the `RD_QUANTILE` quantile of class scores on the separately reserved Base Support images. The CUB200, CIFAR100 and MiniImageNet profiles use five images per class for both threshold calibration and incremental detection. The quantile applies to each class, so the chance of any proposal depends on the number of classes in a Session. `[Expert-Admission]` reports whether a proposal preserves historical visual alignment and anchor classification. The runner reduces the new router bias or removes the candidate if necessary. FOMAML continues to use disjoint Base Support and Query sets.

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

$D$ contains the row sums of $\widetilde A$. A signed cosine row with degree at or below 0.000001 uses its absolute edge weights for the degree. The graph is rebuilt from raw visual centers after each Session. Queries and graph-calibrated centers share the same normalized visual space. The graph output $U$ supplies the centers for the global visual classifier.

The correction has norm at most 0.1 in the original space. The runner also rescales each correction to at most 5% of its prototype's whitened norm, bounding the rotation in the scoring space by 2.87 degrees. Historical rows of $P$ stay fixed at creation. Rows of $U$ can change as new classes join the graph. The graph and Base semantic classification use CLIP class-name prompts. Description embeddings can group classes for the Base routing loss. Inference uses only visual scores.

### Accounting for the number of Support images

The v5 profiles enable `TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES`. All classes still share one visual cosine classifier. A mean of five independent images typically has more sampling variance than a full Base mean. This can rotate its normalized direction away from the shared component. The graph output receives a bounded correction in the shared metric to compensate for that effect.

Let $m$ be the mean of the whitened unit Base centers, $S$ their mean squared distance to $m$, and $r$ the mean reciprocal Base Support count. Estimate the within-class trace $W$ by pooling squared residuals around each class's mean of whitened unit Base anchors, divided by the residual degrees of freedom. These anchors already exist in v3. Under independent sampling, the expected squared norm of a mean of $n$ unit vectors is $1-W(1-1/n)$. Use $B=S[1-W(1-r)]$ as a scale estimate for between-class dispersion. For an incremental class with $n$ unique sources and whitened unit graph center $u$, compute

$$
a=\sqrt{1+W\max(1/n-r,0)/B}-1,\qquad
u'=\operatorname{normalize}\left(u+\frac{a m}{\max(1,10a\lVert m\rVert)}\right).
$$

This approximates matching the root mean square spread of the class means. The extra displacement before normalization is at most 0.1 in scoring space. It is separate from the graph's own 0.05 bound. Degenerate dispersion, zero residual degrees of freedom and full-data counts give the original direction. Base rows receive no extra shift. Final Base accuracy can still change through competition with incremental classes. Flipped views do not increase the count. Raw birth centers, graph weights and the shared metric remain fixed. The same rule applies to the current training bank, historical anchor checks and the final classifier. No evaluation images or labels enter the correction.

## Run PC-MoE

From the repository root, run each dataset with its own Support manifest and checkpoint directory. The CUB200 profile trains Base from CLIP and expects `data/CUB_200_2011/CUB_200_2011/images.txt` alongside the images directory. CIFAR100 expects `data/CIFAR_100/cifar-100-python`. MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Use `--resume` with a checkpoint from the same relation-transfer profile. Archived CUB200 BiMC experiments use `configs/trainers/pcdmoe_cub200_bimc.yaml` and their own checkpoint policy.

A matching v3 **Session 0** checkpoint resumes directly at Session 1. The CUB profile writes to `checkpoints/pcmoe_cub200_relation_v5`. Use a fresh destination directory to preserve the v3 checkpoints. Only matching v5 incremental checkpoints can continue a v5 run. Legacy v1 and v2 Base checkpoints still require the original classifier refit. The v4 policy is incompatible.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v3/session_00.pth
```

For a classifier-only comparison, `--score_v3` evaluates a single existing v3 incremental checkpoint. Both variants use the same frozen encoder and identical evaluation images. This writes a log only and cannot measure changes to expert adaptation during a full v5 run.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v3/session_10.pth --score_v3
```

MiniImageNet maps standard WordNet IDs to the fixed class names. Other labels follow the training CSV's first occurrence. Test rows always reuse the training map. If an old shuffled training CSV assigned different class numbers, start fresh with a separate Support manifest and checkpoint directory.

The `[Timing]` log breaks down each Session, including evaluation and checkpoint writing. The two Base streams share B0–B7. Incremental adaptation caches just the deterministic Support prefix for repeated prototype construction. It reruns B8–B11 with current experts at each step and re-encodes the full Support after freezing. Reuse decisions share a single RD scan until a block changes.

With checkpointing enabled, each invocation writes a timestamped `train_*.log` in the checkpoint directory. `[Relation-Eval]` reports original-space cosine accuracy, shared-metric accuracy and graph accuracy on identical image features. `graph_acc` and `graph_task_acc` report the graph before the sampling correction. `final_acc` and `final_task_acc` report the deployed classifier. `shot_delta_pp` gives their difference in percentage points. During v5 training the graph diagnostic uses the current v5 encoder, so only the frozen comparison can isolate the classifier on an archived v3 encoder. Test labels serve exclusively for reporting. The CUB200 5-shot profile compares Current with the supplied Session baselines, final AA with 80.12909% and final PD with 11.54 points. `[Task-Delta]` reports each task's difference from its reference in percentage points.
