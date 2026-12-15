# Prototype-Calibrated Dynamic MoE for FSCIL

PC-MoE combines three mechanisms:

- Dynamic visual representation through residual experts and a shared Softmax router.
- Layerwise expansion guided by representation descriptors (RDs) and expert initialization from FOMAML templates.
- BiMC prototype calibration within and across modalities, followed by a single global cosine classifier.

## Base stage

1. Train Base experts and their unified Softmax routers.
2. Fit each RD independently with reconstruction loss.
3. Split source-exclusive Base RD reference samples into reconstruction-statistic calibration and threshold-validation subsets. For each layer, validate the fixed threshold and its safety margin with class-held-out pseudo Sessions under the configured false-trigger budget. Reinitialize the temporary RD in each fold: copying a descriptor already fitted on held classes would invalidate that holdout. Live RDs remain unchanged by this validation.
4. Reserve source-disjoint episodic Support and Query sets for the existing RD and FOMAML stages. The CUB200 profile also loads the manifest-bound Base recipe for its audited Base refit protocol.
5. `BASE_FINAL_REFIT_FULL_SUPPORT=True` refits on all available Base training sources after that separate recipe has frozen. It requires a fixed recipe and disables Query-selected specialization. The episodic Support and Query pools still have disjoint source identities, but both were seen by this final supervised Base refit; they must not be reported as independent of final Base pretraining. RD optimizer and calibration source isolation is retained through a separate RD training loader.

`BASE_TRANSFER_ENABLE` adds Base-only frozen-feature consistency and semantic-group router supervision to teacher classification. `CHECKPOINT.BASE_ADAPTER_INIT` imports only audited functional Base tensors after exact frozen-CLIP and source-manifest checks; it imports neither the historical classifier nor its RDs. `BASE_ADAPTER_REFIT=True` then reopens only Base MoE parameters under the existing freeze policy and trains them again before the incremental lifecycle. These are candidate configurations, not evidence of meeting the benchmark.

## Incremental stage

For each layer in shallow-to-deep order, compute each support sample's standardized reconstruction error against every historical RD. A sample is novel only when all historical RDs exceed the fixed Base-derived threshold. Aggregate sample minimum-RD scores by class median, then take the maximum class score for the Session. Add at most one expert per triggered layer. Validate thresholds with class-held-out Base descriptors under a covered-session false-trigger budget.

The new functional expert is initialized from its layer-specific FOMAML template and trained with the calibrated full-Support classifier. Its paired RD is initialized from the corresponding historical RD plus a trainable low-rank residual. Train the RD separately with reconstruction loss. Then optimize only the new expert and new router column with current-Session classification, L2-SP, and the existing historical routing, layer-feature, and final-feature preservation losses. The routing objective preserves the relative responsibilities of historical experts while penalizing new-expert mass on historical anchors. The layer objective measures changes to the complete Softmax mixture on the same anchors. Historical experts, RDs, router columns, and CLIP remain frozen.

`INCREMENTAL.HISTORICAL_CE_WEIGHT` additionally trains the newest modules against historical anchor labels in the same full seen-class classifier, including the new prototypes. It uses the existing cached frozen-prefix anchors and detaches immutable prototype/feature targets. It does not create an additional classifier. This addresses old/new classification competition that a cosine feature-preservation term alone does not measure.

## Prototype calibration and inference

The dataset trainers all use BiMC. Within the visual modality, a dense similarity-weighted mixture of Base visual centers calibrates each novel full-Support center. Within the text modality, CLIP prompts are combined with class descriptions. The cross-modal stage fuses the visual and text centers into one normalized prototype per class.

The checkpoint retains the visual center and real training anchors for each class at its birth Session. After the encoder changes, replay the same anchors with the current encoder and use their mean feature displacement to align the historical centers before BiMC. Both training and inference use an ordinary global cosine classifier over all seen classes. On import of the archived CUB200 checkpoint, the original visual centers are recovered from the stored calibration and Base prior.

`PCDMOE.PROTOTYPE_VIEWS=2` pools canonical and horizontally mirrored features into one direction per Support source before averaging the class. It preserves the original 1-shot/5-shot source counts. Base banks, incremental training banks, final novel states and FOMAML Support all use this same pooling; meta Query and inference use one canonical view. The frozen recipe explicitly records the view protocol and rejects a mismatching configuration. RD inputs and historical feature anchors retain their original single-view protocol. This optional estimator must earn its performance acceptance independently.

## Performance acceptance

`PERFORMANCE_ACCEPTANCE.ENABLE=True` logs `[Performance-PASS]` or `[Performance-MISS]` and stores the result with each Session's classifier diagnostics. The runner saves the Session checkpoint and advances in both cases. CUB200 compares each `Current` against the corresponding baseline using strict `>`, then checks final PD < 8.0 and AA ≥ 78.0. PD uses Session 0 accuracy minus current accuracy. AA averages Current across the completed Sessions.

## CUB200 full run

From the repository root, run all eleven Sessions starting at Session 0. The configured audited Base adapter initialization and fixed seed-1 Support manifest are loaded automatically.

```powershell
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_bimc.yaml
```

The archived visual-relation run had Current of 87.43%, 85.43%, 83.44%, 80.95%, and 79.69% in Sessions 0–4. To preserve that prefix and evaluate BiMC on Sessions 5–10, resume in a separate output directory.

```powershell
python main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/pcdmoe_cub200_bimc.yaml --resume checkpoints/pcdmoe_cub200_base_visual_geometry/session_04.pth TRAINER.BiMC.CHECKPOINT.DIR checkpoints/pcmoe_cub200_bimc_resume_s4
```

## CIFAR100 and MiniImageNet

Run each from the repository root in the existing PyTorch environment.

```powershell
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/pcdmoe_cifar100.yaml
python main.py --data_cfg configs/datasets/miniimagenet.yaml --train_cfg configs/trainers/pcdmoe_miniimagenet.yaml
```

Run these commands one at a time on a single GPU. Both configurations use 60 Base classes followed by eight 5-class, 5-shot Sessions. CIFAR100 expects `data/CIFAR_100/cifar-100-python`; MiniImageNet expects `data/miniimagenet/images` and `data/miniimagenet/split/{train,test}.csv`. Trainer configurations override the older dataset root values. The descriptions shipped in this repository cover all 100 classes of each local dataset.

Each dataset owns its BiMC checkpoint directory and fixed Support manifest. These configurations train Base experts from frozen CLIP with dataset-native sources, then report Current, AA and PD. The existing source-disjoint Base RD calibration and FOMAML stages remain enabled. Large Base historical-anchor sets are selected by the same deterministic source hash before encoding, bounding prefix-cache memory without changing anchor identities.

Validation on the local real datasets: both have 50,000 training / 10,000 test examples and nine Sessions. CUDA Base forward/backward, frozen-backbone gradients, first/last incremental 25-source Support banks (five sources per class), description encoding, and four-layer RD feature collection passed. The full nine-Session performance runs remain unverified.
