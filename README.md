# Brain MRI research

Project repository: https://github.com/amirhoseinnaderali-pixel/MRI

Four-class **2D MRI** classification: glioma, meningioma, pituitary, notumor.
Research only. This does not diagnose arbitrary brain images or rule out disease.
The <1% error target is an experimental objective, not a measured result or guarantee.

## Latest experiment · MRI07

[Source modules](experiments/mri07/src/) · [Kaggle notebook](experiments/mri07/MRI07.ipynb) · [Reported results and limitations](experiments/mri07/README.md) · [Operating points](experiments/mri07/results.csv) · [Robustness](experiments/mri07/robustness.csv)

The five Python files in `experiments/mri07/src/` were extracted from the archived notebook at `fbebb475`, including the corrected OS import in the model module. The notebook writes its own embedded copies. Run the scripts directly to test edits in `src/`.

For a quick run in a configured two-GPU Kaggle environment, start at the repository root with the dependencies listed in the notebook installed.

```bash
python experiments/mri07/src/mri07_run.py --mode quick --stage all \
  --out /kaggle/working/MRI07_quick --cache /kaggle/working/MRI07_cache \
  --weights /kaggle/working/MRI07_weights --devices 0,1 --batch 24 --workers 2
```

The archived run reported 97.81% four-class accuracy on 1,504 internal images and 93.87% on 2,626 external images. Patient independence remains unverified, and external cohort coverage is incomplete. These exploratory results do not establish clinical safety.

## Protocol

- Source: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), **Masoud Nickparvar**, pinned version **2**, 7,200 images as listed on its data card. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images combine Figshare, SARTAJ and Br35H; this project performs grayscale/padding/resizing, duplicate screening and the documented augmentation. No source images or private patient data are redistributed in this repository. Attribution and version are saved in each run.
- Preserve source Training/Testing. Exclude files explicitly named `aug`, unreadable files, conflicting-label duplicate groups and development images overlapping test groups. Exact copies are deduplicated. Every exclusion is logged.
- Group near-duplicates using pHash (including horizontal flips), threshold <=4. Validation is one fixed stratified group fold of development, seed 431. This heuristic does not establish patient independence. Optional `--patient-map` requires an `image_path,patient_id` CSV covering every included image; no patient ID is guessed from class/file names.
- The source Testing images have already been explored in the earlier MedicalBench project. This is an exploratory benchmark, not a fresh external test. No test score is used for model selection in this run.
- Train ImageNet-pretrained ConvNeXt-Tiny and EfficientNet-B3, one process per T4, concurrently. This uses both GPUs without distributed gradient synchronization. Save train accuracy, validation accuracy/F1 and resumable last/best checkpoints.
- Select original, horizontal-flip averaging or equal two-model ensemble by validation macro F1 then log loss. Freeze checkpoint hashes and plan before final scoring.
- Score **every** included test image, coverage 100%, under clean, low/high contrast, blur, JPEG compression, lower resolution, fixed noise and rotation. No confidence-based omission inflates accuracy. Synthetic variants are not independent test samples or evidence of cross-hospital generalization.
- Report accuracy, errors, macro F1, confusion matrices, per-class sensitivity/specificity and exact 95% binomial intervals. Intervals assume independent samples, which is not established without patient identifiers. Report both observed <1% error and whether its upper confidence bound is <1%.

## Run

`BrainMRI_Kaggle.ipynb` is self-contained and writes the reviewed source to `/kaggle/working/brain_mri.py`. Set GPU T4 x2 and internet on. Outputs are saved under the working directory. Do not mix previous smoke checkpoints into real model selection.

Manual commands:

```bash
python brain_mri.py prepare --root DATA --out prepared
CUDA_VISIBLE_DEVICES=0 python brain_mri.py train --root DATA --out runs/convnext --model convnext_tiny.fb_in22k_ft_in1k
CUDA_VISIBLE_DEVICES=1 python brain_mri.py train --root DATA --out runs/efficientnet --model efficientnet_b3.ra2_in1k --seed 733
python brain_mri.py select --root DATA --checkpoints runs/convnext/best.pt runs/efficientnet/best.pt
python brain_mri.py test --root DATA
```

Resume a model with the original arguments plus `--resume runs/convnext/last.pt`. Epoch-wise seeding is repeated; exact cross-hardware reproducibility is not guaranteed. Test output paths cannot be overwritten. A failed test needs a separately named output directory and its failed output must be retained.

## Provenance and status

Architecture and audit design were informed by the user-authorized Claude session (Sonnet 5.6 Medium, as labeled by the service) and Hooshi's model labeled Claude Fable 5.2 in very-deep mode. Their design suggestions were read and critically reviewed; see MODEL_REVIEW.md. The training implementation here was written and tested in Codex. Neither service's advice proves accuracy or patient independence.

Real GPU training, model quality and stress-test results are pending until the Kaggle run completes. No hospital validation or external-site study has been performed. Input support is 2D JPEG/PNG-like files, not DICOM/NIfTI volumes, CT, pathology, all brain diseases, or all MRI sequences. No validated out-of-distribution detector is supplied.

## Inference after training

```bash
python infer.py image.png --selection BrainMRI_artifacts/selection.json --checkpoint-root BrainMRI_artifacts
```

Every output requires expert review. All four scores are reported; confidence alone does not detect an unsupported image. This command does not claim that arbitrary brain images can be diagnosed.

After the run, `python report_uncertainty.py --results test_results` checks the same images and labels across all eight conditions. It reports missed tumors per tumor image, false alarms per no-tumor image, image-level confidence bounds and duplicate-group bootstrap intervals. pHash groups are not verified patients. A zero-error bootstrap is not proof of zero risk.

Single-image research inference always requires expert review. When the highest score is for the no-tumor class, `research_label` is null and the output explicitly warns that a tumor cannot be ruled out. The benchmark retains all predictions for error accounting. This display safeguard does not improve measured accuracy.
# Robust experiment

Run **BrainMRI_Robust.ipynb** with two T4s, internet and the attached Masoud Nickparvar dataset v2. The earlier notebook preserves the original baseline. The new experiment uses ConvNeXt V2 Tiny and EfficientNet V2 S with ImageNet initialization. It applies random resolution reduction and JPEG compression in training. The validation checkpoint maximizes the lower of clean and 96px macro F1. The final choice maximizes the lowest validation accuracy across eight conditions, breaking ties by fewer missed tumors, macro F1 and log loss.

The audit compares full and foreground hashes on both orientations. It preserves readable source test images, including conflicting labels, and excludes overlapping development groups. Test membership differs from the baseline. Compare only on shared images for paired estimates. The 96px challenge is a known training target. The eight conditions use the same underlying images, and the source test has already been inspected. Independent patient data are required for confirmation.

The older [medicalbench report](https://github.com/amirhoseinnaderali-pixel/medicalbench-v3/blob/main/results/full-run/leaders.csv) shows 97/100 for CvT and 77/80 on the held subset. Its pretrained weights have uncertain training overlap. The [Cheng dataset](https://doi.org/10.6084/m9.figshare.1512427.v5) contributes to the source collection. The other sections below describe the baseline.

