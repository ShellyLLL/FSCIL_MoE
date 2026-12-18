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

The runner fits $W_v$ by classifying labeled Base training embeddings in the shared metric. The default fit uses 10 epochs at learning rate 0.001. When an expert is trained in a later Session, its classification loss uses the v5 whitening matrix and the graph-transformed prototype bank. The final angular rescaling below applies only when scoring the frozen model.

After all decisions and updates in an incremental Session, the runner freezes the final encoder and extracts the complete Support set again. Every new class gets a raw visual center, including in Sessions where all blocks reuse experts. With two-view pooling, a canonical image and its horizontal flip still count as one source.

Let $P$ be the unit visual centers, $\bar P$ their row mean and $T$ the normalized class-name text embeddings of the same seen classes. The signed residual graph removes the common visual component before propagation. The shared $W_v$ starts at zero, so the initial classifier uses the original centers.

$$
\widetilde A = TT^\top + I, \quad G=D^{-1/2}\widetilde A D^{-1/2}, \quad
\Delta = \operatorname{normalize}_{\rm row}(G(P-\bar P)) W_v, \quad
U_i=P_i+\frac{\Delta_i}{\max(1,10\lVert\Delta_i\rVert_2)}.
$$

$D$ contains the row sums of $\widetilde A$. A signed cosine row with degree at or below 0.000001 uses its absolute edge weights for the degree. The graph is rebuilt from raw visual centers after each Session. Queries and graph-calibrated centers share the same normalized visual space. The graph output $U$ supplies the centers for the global visual classifier.

The correction has norm at most 0.1 in the original space. The runner also rescales each correction to at most 5% of its prototype's whitened norm, bounding the rotation in the whitened space by 2.87 degrees before the final metric rescaling. Historical rows of $P$ stay fixed at creation. Rows of $U$ can change as new classes join the graph. The graph and Base semantic classification use CLIP class-name prompts. Description embeddings can group classes for the Base routing loss. Inference uses only visual scores.

### Accounting for the number of Support images

The v5, v6 and v7 profiles enable `TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES`. All classes still share one visual cosine classifier. A mean of five independent images typically has more sampling variance than a full Base mean. This can rotate its normalized direction away from the shared component. The graph output receives a bounded correction in the shared metric to compensate for that effect.

Let $m$ be the mean of the whitened unit Base centers, $S$ their mean squared distance to $m$, and $r$ the mean reciprocal Base Support count. Estimate the within-class trace $W$ by pooling squared residuals around each class's mean of whitened unit Base anchors, divided by the residual degrees of freedom. These anchors already exist in v3. Under independent sampling, the expected squared norm of a mean of $n$ unit vectors is $1-W(1-1/n)$. Use $B=S[1-W(1-r)]$ as a scale estimate for between-class dispersion. For an incremental class with $n$ unique sources and whitened unit graph center $u$, compute

$$
a=\sqrt{1+W\max(1/n-r,0)/B}-1,\qquad
u'=\operatorname{normalize}\left(u+\frac{a m}{\max(1,10a\lVert m\rVert)}\right).
$$

This approximates matching the root mean square spread of the class means. The extra displacement before normalization is at most 0.1 in whitened space. It is separate from the graph's own 0.05 bound. Degenerate dispersion, zero residual degrees of freedom and full-data counts give the original direction. Base rows receive no extra shift. Final Base accuracy can still change through competition with incremental classes. Flipped views do not increase the count. Raw birth centers, graph weights and the shared metric remain fixed. The same rule applies to the current training bank, historical anchor checks and the final classifier. No evaluation images or labels enter the correction.

### Shared visual cosine in v6

With `TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC` enabled, use the same $m$ defined above, computed from raw Base centers before graph propagation. For every whitened unit query and every whitened unit prototype after the sampling correction, compute

$$
f(z) = \operatorname{normalize}(z-(z^\top m)m),\qquad
\hat y = \arg\max_c f(z_x)^\top f(u'_c).
$$

A large shared component can dominate the cosine even for different classes. Along its axis the multiplier is $1-\lVert m\rVert^2$, the mean squared dispersion of the Base unit directions. Orthogonal components keep their scale. The magnitude of the mean matters, so leave $m$ unnormalized. For a single class or negligible dispersion the implementation keeps the original cosine. The graph and sampling bounds apply before this coordinate change. The final angles can differ.

The deployment metric depends only on the frozen Base training centers. It stays fixed across Sessions and uses no query statistics or task labels. The expert training loss, graph fit, admission tests and birth centers keep the v5 coordinates. This makes it possible to reproduce the v6 predictions from individual v5 checkpoints.

### Visual features and shared metric in v7

After each encoder is frozen, compute one normalized feature per training source. For CUB200, `VISUAL_READOUT: multiscale` pools the standard 224-pixel view and a centered 160-pixel crop resized to 224. The crop retains approximately the minimum area used for incremental training. Both scales use the configured mirror setting. Support and query images go through exactly the same operations. This doubles the number of visual passes for deployment compared with the standard pair of views. Each original image still counts once. Refit the original whitening transform and graph on these Base features. Keep the v6 direction rescaling after the shot correction, with the direction estimated from the new Base means. The 2.87-degree bound applies before this rescaling.

For CIFAR100 and MiniImageNet, `VISUAL_READOUT: hidden` uses the final adapted CLS embedding after the visual LayerNorm, before the 768-to-512 CLIP projection. This needs no extra crop or extra encoder pass per query. The projected features remain available for the existing alignment objective, expert adaptation, and paired diagnostics. Text embeddings enter the visual graph through the class adjacency matrix, which is independent of the visual feature dimension.

For this hidden CLS readout, let $M$ denote the original within-class whitening factor estimated on the new Base features. Compute $m$ as the mean of the unit Base centers after applying $M$. The factor for the shared cosine is

$$
M_7=M\left(I-\frac{mm^\top}{1+\sqrt{1-\lVert m\rVert^2}}\right).
$$

The factor in parentheses squares to $I-mm^\top$. This applies the Base dispersion once to the inner product. Fit the visual graph weights on labeled Base training sources in this metric. Use the same metric for the graph displacement bound, shot correction, and cosine prediction. The graph correction alone therefore stays within 2.87 degrees in the scoring space. Both readouts fit using training images and labels only.

The deployed bank stores one raw mean per class at its birth and the Base metric, graph transform and features for the existing Base anchor IDs. The original optimization state remains intact. At each session only the current Support is encoded. Historical raw means stay fixed. Each evaluation computes the global cosine against the new bank. Reference scores use the unscaled projected views solely for diagnostics.

## Run PC-MoE

From the repository root, run each dataset with its own Support manifest and checkpoint directory. The CUB200 profile trains Base from CLIP and expects `data/CUB_200_2011/CUB_200_2011/images.txt` alongside the images directory. CIFAR100 expects `data/CIFAR_100/cifar-100-python`. MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Use `--resume` with a checkpoint from the same relation-transfer profile. Archived CUB200 BiMC experiments use `configs/trainers/pcdmoe_cub200_bimc.yaml` and their own checkpoint policy.

To evaluate an existing v5 run without retraining the encoder, provide its original Base checkpoint (v3 or v5) and the directory containing each incremental checkpoint. Use the same dataset and class order. This example uses the v3 Base from which the v5 run started.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml \
  --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml \
  --resume checkpoints/pcmoe_cub200_relation_v3/session_00.pth \
  --replay_v5 checkpoints/pcmoe_cub200_relation_v5
```

Replay restores the frozen encoder at each Session. It verifies the Support manifest, saved accuracy history and previous raw centers. The Base deployment fit runs once. Each later session encodes only its own training Support for the deployment bank. All three scores use the same test images. The CUB multiscale classifier also uses a centered crop and its mirror. Compare `saved` and `reproduced` in `[Frozen-v5]` to check the input run. All three curves and their endpoint PD and AA are recomputed from scratch. The command writes only a log to the configured output directory. Use `--end_session` for a shorter prefix.

For regular training, omit `--replay_v5`. The profiles deploy v7. A matching v3, v5 or v6 Base checkpoint starts with a new deployment fit and a fresh Session 0 evaluation. A v7 incremental resume requires a matching v7 checkpoint including all prior birth means. The CUB output directory is `checkpoints/pcmoe_cub200_relation_v7`. Keep the input run in a separate directory. To reproduce v5, use `TRAINER.BiMC.PCDMOE.VISUAL_READOUT legacy` and a distinct checkpoint directory. For v6, also set `TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC True`. Legacy v1 and v2 Base checkpoints still require the original classifier refit. The v4 policy is incompatible.

For a classifier-only comparison, `--score_v3` evaluates a single existing v3 incremental checkpoint. Both variants use the same frozen encoder and identical evaluation images. This writes a log only and cannot measure changes to expert adaptation during a full v5 run.

```sh
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_5shot.yaml --resume checkpoints/pcmoe_cub200_relation_v3/session_10.pth --score_v3
```

MiniImageNet maps standard WordNet IDs to the fixed class names. Other labels follow the training CSV's first occurrence. Test rows always reuse the training map. If an old shuffled training CSV assigned different class numbers, start fresh with a separate Support manifest and checkpoint directory.

The `[Timing]` log breaks down each Session, including evaluation and checkpoint writing. The two Base streams share B0–B7. Incremental adaptation caches just the deterministic Support prefix for repeated prototype construction. It reruns B8–B11 with current experts at each step and re-encodes the full Support after freezing. Reuse decisions share a single RD scan until a block changes.

With checkpointing enabled, each invocation writes a timestamped `train_*.log` in the checkpoint directory. `[Relation-Eval]` reports original-space cosine accuracy, shared-metric accuracy and graph accuracy on identical image features. `graph_acc` and `graph_task_acc` report the graph before the sampling correction. `final_acc` and `final_task_acc` report the deployed classifier. `shot_delta_pp` measures the change from the sampling correction before any final direction rescaling. `v5_acc`, `v6_acc` and the corresponding task accuracies report both classifiers. `deployed` identifies the configured prediction rule. `direction_delta_pp` measures the change from v5 to v6. `gained`, `lost` and `net_correct_by_task` count changes in correctly classified images relative to v5. In v7 runs, `v7_delta_vs_v6_pp` and `net_vs_v6_by_task` compare v7 directly with v6. During v5 training the graph diagnostic uses the current v5 encoder, so only the frozen comparison can isolate the classifier on an archived v3 encoder. Test labels serve exclusively for reporting. The CUB200 5-shot profile compares Current with the supplied Session baselines, final AA with 80.12909% and final PD with 11.54 points. `[Task-Delta]` reports each task's difference from its reference in percentage points. At the end, `[Baseline-Comparison]` separates strict wins, ties and losses across sessions. Positive final and AA deltas and a negative PD delta favor the new run.
