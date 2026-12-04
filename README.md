# Prototype-Calibrated Dynamic MoE for FSCIL

The candidate architecture has two separate but coordinated mechanisms:

- Dynamic visual adaptation through paired functional experts and representation descriptors (RDs), with one Softmax router over every deployed expert.
- Text-semantic retrieval of related Base classes, followed by calibration of each novel visual prototype using the corresponding Base visual prototypes.

## Base stage

1. Train Base experts and their unified Softmax routers.
2. Fit each RD independently with reconstruction loss.
3. Split source-exclusive Base RD reference samples into reconstruction-statistic calibration and threshold-validation subsets. For each layer, set its fixed novelty threshold to the maximum, over threshold-validation samples, of the minimum standardized reconstruction error across historical RDs.
4. Reserve Base-manifest-disjoint pseudo-incremental 5-shot Support and Query sets. Exclude them from Base adapter training. Select one scalar semantic calibration coefficient on the independent Query set and freeze it for all later Sessions.

## Incremental stage

For each layer in shallow-to-deep order, compute each support sample's standardized reconstruction error against every historical RD. A sample is novel only when all historical RDs exceed the fixed Base-derived threshold. If any support sample triggers, add at most one expert at that layer for the Session; otherwise reuse the pool.

The new expert is initialized from the selected historical expert. Its paired RD is initialized from the corresponding historical RD plus a trainable low-rank residual. Train the RD separately with reconstruction loss; then optimize only the new expert and new router column with current-Session classification, L2-SP, historical routing-distribution preservation, layer-level suppression of the newest expert on old anchors, and final feature-anchor preservation. The routing objective preserves the relative responsibilities of historical experts under the pre-expansion router while penalizing new-expert mass; the layer objective penalizes the newest gated residual on historical route/expert-input anchors. Historical experts, RDs, router columns, and CLIP remain frozen.

## Prototype calibration and inference

For each novel class, construct one normalized visual prototype. Text semantics retrieve Top-K Base classes, whose visual prototypes form a visual prior. Apply the one fixed Base-validated coefficient to mix the novel visual prototype and its prior. Historical class prototypes remain immutable. Source-exclusive LOO is a training-only mechanism; it is not used to select the semantic coefficient. One-shot training support uses its full-support prototype as the deterministic fallback.

Inference uses one current visual feature and one global cosine classifier over all seen-class prototypes. There is no Task ID, class mask, task-specific classifier, or second text classifier.

## Architecture-only checks

Run unit tests, lifecycle tests, checkpoint roundtrip and freeze/feature-space assertions before any real-dataset performance acceptance. Do not begin real-dataset acceptance until these architecture checks pass.
