# Independent design review

The user requested assistance from both Claude and the Hooshi model labeled **Claude Fable 5.2**, with the service's **very deep** setting. Their outputs are suggestions, not independent verification or measured model results.

Claude supplied a six-file draft and emphasized augmented copies, group-level splitting, validation-only selection and a GPU smoke/resume check. Its draft had not run on real Kaggle GPUs. This project's reviewed implementation follows those design checks but is a separate implementation.

Fable's initial review was retrieved after Hooshi access resumed. Useful points applied or explicitly documented:

- Image clusters cannot prove patient independence; genuine patient identifiers and an external cohort are needed for a cross-patient claim.
- Public MRI collections can overlap and the source of the no-tumor class can be a shortcut.
- Fit transformations, weights and method choices using development/validation only; freeze before test scoring.
- Synthetic corruptions do not establish clinical or external-site performance.
- Use FP16 plus gradient scaling on T4; unscale before gradient clipping. Separate single-GPU model processes avoid distributed sampler duplication and metric aggregation pitfalls.
- Confidence intervals based on individual images may be too narrow if slices share patients. Current exact intervals are explicitly labeled with this assumption; no patient-level confidence claim is made.

Not adopted without further evidence: treating generic embedding similarity as a patient identifier, a fixed universal cosine threshold, or a claim that one model family must always be unstable. A source split is retained only after explicit duplicate-group overlap checks. This remains exploratory and is not described as an untouched external clinical test.

A follow-up review of the concrete first-run protocol was requested from Fable. No score threshold or model choice is being changed after viewing test results.
