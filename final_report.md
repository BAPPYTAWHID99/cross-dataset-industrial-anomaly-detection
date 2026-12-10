# Unsupervised Industrial Visual Anomaly Detection

## Abstract

Industrial visual anomaly detection is commonly evaluated on MVTec AD, a mature benchmark on which repeated optimization can obscure how well methods handle new acquisition conditions. This study evaluates a frozen configuration consisting of ImageNet-normalized baseline preprocessing, multi-layer DINOv2 features, a compact PatchCore-style nearest-neighbor memory bank, and Mahalanobis image-level scoring. Under a target-normal-reference protocol, the configuration reaches **0.845 image AUROC** on full MVTec AD, but falls to **0.527** on MVTec AD 2. On VisA it achieves **0.817 image AUROC**. The strong dataset-to-dataset differences show that high performance on a saturated benchmark alone is not evidence of robust industrial deployment.

## Experimental Setup

The selected pipeline is fixed across all evaluations: baseline preprocessing resizes images to 256 × 256 and applies ImageNet normalization; DINOv2 intermediate representations are combined; PatchCore-style nearest-neighbor distances produce pixel anomaly maps; and a Mahalanobis distance over pooled image features produces image-level scores. The feature extractor is pretrained and frozen.

This is a **target-normal-reference adaptation** protocol. For each dataset and category, the frozen feature extractor is run again on that dataset's training split; those target-normal features build its PatchCore memory bank and fit its Mahalanobis reference distribution. Test labels and masks are used only for evaluation. Thus, the pipeline configuration and pretrained weights are frozen, but the normal reference is rebuilt for each dataset; these results are not zero-shot transfer results.

Evaluation uses all 15 MVTec AD categories (3,629 train and 1,725 test images), all 8 MVTec AD 2 categories (2,528 train and 1,084 public-test images), and all 12 VisA categories (7,694 train and 3,127 test images). The reported metrics are image AUROC, pixel AUROC, and AU-PRO (integrated to a false-positive-rate limit of 0.30).

## Results

| Dataset | Image AUROC | Pixel AUROC | AU-PRO |
|---|---:|---:|---:|
| MVTec AD | 0.8446 | 0.7351 | 0.2765 |
| MVTec AD 2 | 0.5270 | 0.6393 | 0.1130 |
| VisA | 0.8170 | 0.7684 | 0.3701 |

## Discussion

The largest observed degradation is on MVTec AD 2: relative to full MVTec AD, image AUROC decreases by **0.318**, pixel AUROC by **0.096**, and AU-PRO by **0.164**. Image AUROC of 0.527 is close to chance, while the pixel metrics indicate that localization also remains weak. This supports the claim that results on MVTec AD do not by themselves establish robustness to a newer evaluation domain.

Distribution shift is a plausible contributor. Changes in illumination can alter the appearance of otherwise normal surfaces, while transparent objects such as vials may provide weak or unstable visual cues. A nearest-neighbor model can then assign high distances to valid target-domain normal patterns or fail to separate subtle defects. These explanations are consistent with the dataset design and aggregate scores, but this experiment does not isolate lighting or transparency as causal factors; controlled per-condition and per-category analyses are needed.

VisA retains an image AUROC of **0.817**, only **0.028** below MVTec AD, and its pixel AUROC and AU-PRO are higher than the MVTec AD aggregate. One possible explanation is that the evaluated defect regions in VisA are more spatially separable by the selected representation and anomaly map. However, aggregate metrics cannot establish that explanation, and category composition, image acquisition, and mask characteristics may also affect the comparison.

The protocol uses target training normals for every dataset. Consequently, the results measure how well the frozen feature-and-scoring recipe adapts its normal reference to each target domain, not how a memory bank trained on MVTec AD transfers unchanged. The AD 2 degradation despite this target-normal reference is particularly concerning for deployment, while the VisA results show that cross-dataset behavior is not uniformly poor.

## Limitations

Localization remains a limitation: full MVTec AD AU-PRO is **0.2765**, and MVTec AD 2 AU-PRO is **0.1130**. The PatchCore component is a CPU-oriented approximation rather than a canonical implementation: it uses a bounded per-category memory bank, grouped feature channels, and nearest-neighbor distances. It may discard useful patch information and does not include all coreset or reweighting procedures used by full PatchCore systems.

The experiments were run on CPU-only hardware, which constrained model and memory-bank scale and made broad hyperparameter sweeps expensive. The qualitative figure contains three deliberately selected examples and should not be interpreted as a representative performance estimate. Finally, category-level Image AUROC is reported in the qualitative figure; AUROC is not defined for a single image, so each image's anomaly score is also shown separately.

## Future Directions

Future work should evaluate test-time adaptation methods that preserve normal-only supervision, learn domain-invariant features, explore more sophisticated segmentation heads and memory-bank selection strategies, and report per-category and per-condition results. Evaluation on the Real-IAD Variety benchmark would provide another test of robustness across acquisition settings and object diversity. Ablations that separately control illumination, transparency, memory-bank size, and feature-layer choice would help determine which factors drive the observed changes.

## Conclusion

The selected foundation-model-based pipeline performs well on some dataset/metric combinations but does not generalize uniformly, with a pronounced drop on MVTec AD 2 even when target-domain normal references are available. These results show that foundation models require domain-specific adaptation and rigorous cross-dataset validation for robust industrial deployment.
