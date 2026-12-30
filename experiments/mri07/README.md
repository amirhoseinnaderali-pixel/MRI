# MRI07 · Kaggle quick run

[Notebook](MRI07.ipynb) · [Operating points](results.csv) · [Internal robustness](robustness.csv)

The ensemble combines ConvNeXt V2 Tiny, EfficientNet V2 S and Swin Tiny. A separate EfficientNet control uses letterboxed images. The quick configuration uses seed 431. Run the notebook with two T4 GPUs and internet access for model weights and the [Nickparvar dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). The archived notebook includes the missing os import fixed during the run.

## Reported image-level results

| Cohort | Images | Four-class accuracy | Macro F1 | Sensitivity | Specificity | Missed tumors | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Internal test | 1,504 | 97.81% | 97.81% | 98.18% | 99.51% | 20 | 2 |
| External subset | 2,626 | 93.87% | 93.17% | 92.25% | 99.28% | 171 | 3 |

The primary threshold stayed at 0.942594 (rounded). External binary AUROC was 0.996. On the external subset, the 5:1 rule missed 43 tumors and produced 15 false positives. Thresholds affect binary decisions only. Review flags were calculated once using the primary rule and reused across rows.

## Interpretation and provenance

- Aggregate values transcribed from the Kaggle run. No independent rerun or raw predictions are included.
- The internal split used 4,254 training, 715 validation and 727 calibration images. No mapped patient IDs or reference masks were available. Primary sensitivity was 99.60% on 512-square images and 82.61% on other sizes.
- The external run used separate preparation cells and the notebook's external stage. It evaluated 2,207 positive and 419 negative images from the reported [BDNeuro-MRI v9](https://data.mendeley.com/datasets/zwr4ntf94j/9) download. The difference between 5,941 expected and 2,626 evaluated images remains unresolved. Exact file hashes were screened. Near duplicates and patient overlap remain possible.
- External evaluation requires the original checkpoints, lock files and prepared CSV (path, patient, site, label). Temporary image IDs were used in this run. Disregard patient summaries and patient-level uncertainty estimates. No patient data, images or weights are distributed here.

Research only. The reported results do not establish clinical safety.
