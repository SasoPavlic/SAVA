# Reproducing the MetroPT study

The study compares SAVA with static and adapted Isolation Forest, a static sparse autoencoder and a static VAE. To examine architecture choice and adaptation, we also compare the fixed and selected VAE under each weight-update policy. Each architecture uses the same initially trained weights for its static and adapted conditions. All comparisons use seed 42, the same 16 failures and the same evaluation timestamps.

## Inspect the results

The [release README](../README.md) maps the paper tables to the result files. The [workflow validation](../paper-results/provenance/workflow_validation.json) and [VAE validation](../paper-results/provenance/vae_validation.json) record which checks passed. The [paired comparisons](../paper-results/vae_contrasts.csv) give warning-time differences for failures detected by both workflows.

## Check the comparisons

The CSV summaries use the precision shown in the paper. The supporting files below let you check the comparisons without training the models again. SAVA appears as `nianetvae_per_maintenance` in the exports.

**Table 7.** The [grouping records](../paper-results/alarm_grouping.json) list notifications, false notifications and detected failures for each rule. A zero gap means separate episodes. Otherwise, consecutive episodes form one notification if the gap is strictly shorter than the specified interval within the same continuous evaluation segment and cycle. Divide false notifications by `far.total_days` in the [event metrics](../paper-results/workflows/iforest_static/event_metrics.json) to get the rate per evaluated day. The percentage change uses Static Isolation Forest as the reference.

**Table 10.** In each VAE's [threshold sweep](../paper-results/workflows/), keep rows with `tp = 10`, take the lowest coverage and break ties with the lower threshold. The episode count is `tp + fp`. Each row in the [matched comparison](../paper-results/vae_matched_recall.csv) gives the workflow directory name. The four models can detect different failures.

**Table 11.** The [chronological comparison](../paper-results/threshold_transfer.json) gives each workflow's early threshold sweep, selection outcome and later counts. The split is at the end of the eighth failure. The target column in the CSV refers to the early period. For the later period, use `tp` for detections and divide `false_episodes` by the evaluated duration in days (`total_points × 10 / 86400`). The study targets are recall of at least 60% and coverage below 20%.

The [sensitivity check](../paper-results/threshold_sensitivity.json) contains eight entries per workflow in chronological order. Entry one uses the first failure for threshold selection and evaluates the remaining record. Entry eight reproduces the later results in Table 11. The evaluation periods differ across entries.

## Reproduce the comparisons on Arnes

Use the MetroPT input identified by the [data contract](../paper-results/data_contract.json), the recorded container images and a fresh output directory. The paper-results folder contains summaries. To repeat model fitting or inference, supply the sensor data and generate or supply the required checkpoints.

1. For the architecture search and five-workflow comparison, use the [study configuration](../configs/metropt_study_v7.yaml). The [batch scripts](../slurm_scripts/) run preparation, search, training, scoring and evaluation. The jobs execute the code installed in the container.
2. For the architecture-by-adaptation comparison, use the [VAE configuration](../configs/metropt_study_v8.yaml). The [submission script](../slurm_scripts/submit_controls.sh) takes the completed workflow artifact directory as a read-only input. It checks the initial checkpoints against the [reference hashes](../configs/metropt_v7_control_reference.json), runs the selected static and fixed adapted conditions, validates their outputs and exports the four-condition comparison. Set `CONTROL_ROOT`, `DONOR_ROOT`, `IMAGE_PATH`, `IMAGE_DIGEST` and `SOURCE_COMMIT` for your environment. Without arguments the script prints its job plan.

## Execution provenance

For the architecture search and five-workflow comparison, the submission records identify the following environment. The saved study manifest contains the source fingerprint but omits the Git revision and image digest.

| Link | Value |
|---|---|
| Commit | `a57acab`, clean working tree |
| Image | `spartan300/nianet:a57acab` |
| Registry digest | `sha256:40e2c9375c8157d83f4312d6df2c7cc481605d6b18ef67dbdb5fb8ecc8d47aa8` |
| SIF | `/d/hpc/home/sasop/images/nianet-a57acab.sif`, pulled by digest |
| `source_contract_fingerprint` | `5c00be697edc6738f92de35b54606d6fcba1fdb5c1ba125bd94cf677c5d5db90` |
| `study_config_fingerprint` | `0489691458e03e6e13081ab7a86d360d728a3a031a0a59d40e2f693625e0ccdc` |
| `data_contract_fingerprint` | `101ace39be5c12c5dce908bd379e53945fbc9bde14d86eaee4b28f9094a05d47` |

The [VAE execution record](../paper-results/provenance/vae_execution.json) gives the image digest, source revision and job identifiers for the selected static and fixed adapted conditions.
