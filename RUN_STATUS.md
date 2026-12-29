# Run status

- Kaggle: https://www.kaggle.com/code/amirhoseinnaderali/brain-mri-research-convnext-efficientnet-t4x2
- Notebook title: Brain MRI Research - ConvNeXt EfficientNet T4x2
- Version 1: MRI v1 - audited split, two models, stress tests
- Version 1 failed because the batch session could not attach the dataset. The interactive two-T4 session completed and was saved as version 2.
- Source: Masoud Nickparvar Brain Tumor MRI Dataset, version 2, CC BY 4.0.
- Local checks: Python source compiles; two protocol tests pass (planted exact/flip leakage, conflict quarantine, patient grouping, exclusion accounting, exact intervals and deterministic corruptions). Synthetic CPU forward/backward training and checkpoint resume pass using a small untrained MobileNet. This is a functional check, not an MRI accuracy measurement.
- Full synthetic integration check also passed: train, reject smoke checkpoint, freeze validation selection, evaluate all eight stress conditions and compute supplementary uncertainty. The local smoke harness initially needed a multiprocessing main guard on macOS; the production CLI already has one.
- Kaggle Version 1 was uploaded from initial commit `50beab8`. Later local changes add inference, supplementary reporting and CPU fallback convenience; the active GPU training configuration is unchanged.
- Version 2 combined ConvNeXt Tiny and EfficientNet B3. On 1,433 source test images the clean result was 75 errors (94.77% accuracy), including 43 tumor images predicted as no tumor. The 96px result was 209 errors (85.42% accuracy).
- The robust experiment is running in the interactive draft. GPU and dataset access passed. See BrainMRI_Robust.ipynb. The target is 98% accuracy per condition at full coverage. The source test is exploratory and patient independence remains unverified.
- Claude and Hooshi Fable 5.2 design reviews were read. The services' recommendations are documented in MODEL_REVIEW.md, with their limitations.

No sub-1% error result has been measured or claimed.

GitHub: https://github.com/amirhoseinnaderali-pixel/MRI . The user created this empty public repository and signed in through the browser. The previous CLI token lacked repository-creation authority; code upload is being completed through the authorized browser session.
