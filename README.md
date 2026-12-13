# SAVA for railway compressor failure warning

A railway compressor can run differently after a failure. Can a warning model keep up with those changes? SAVA (Selection and Adaptation of Variational Autoencoders) learns to reconstruct sequences of sensor readings from the compressor. Persistent reconstruction errors can trigger a warning. SAVA searches for a recurrent network architecture once, then updates its weights as operating data become available between reported failures.

We tested SAVA on the MetroPT-3 record from a metro train in Porto. With thresholds chosen on the full record, SAVA and Static Isolation Forest each detected 10 of 16 failures. SAVA raised fewer but longer alarms, covering 18.75% of readings compared with 12.03% for the forest. When we grouped alarms less than 30 minutes apart, the forest produced fewer false notifications per day.

At ten detections, fine-tuning the selected architecture reduced alarm episodes from 395 to 312. The count changed little for the fixed architecture. Choosing a threshold for later operation proved more difficult. With thresholds set on the first eight failures, SAVA detected three of the last eight. Both forests detected six and kept coverage below 20%. The study used one compressor record and one random seed.

## Explore the results

You can open the result files directly on GitHub.

| If you want to see… | Start here |
| --- | --- |
| How SAVA compares with the four baselines | [Workflow comparison](paper-results/workflow_comparison.csv). Read `tp` for failures detected, `far_per_day` for false alarms per day and `coverage_percent` for the share of readings under alarm. |
| How recurring alarms affect the comparison | [Table 7 · Alarm grouping](paper-results/alarm_grouping.csv) compares SAVA and Static Isolation Forest with separate episodes and with gaps under 5, 10 or 30 minutes. |
| What changes when the network updates its weights | [Table 9 · Four VAE conditions](paper-results/vae_conditions.csv) uses each model's original threshold. [Table 10 · Matched recall](paper-results/vae_matched_recall.csv) compares all four at ten detections. |
| Whether thresholds transfer to later cycles | [Table 11 · Threshold transfer](paper-results/threshold_transfer.csv) shows the thresholds selected on the first eight failures and results on the last eight for all seven workflows. |
| Which failures received a warning, and how early | [Failures by workflow](paper-results/failures_by_workflow.json). For timing differences between VAE variants, the [paired comparisons](paper-results/vae_contrasts.csv) use the failures both detected. |
| Which architecture the search chose | [Selected network](paper-results/selected_architecture.json) and [objectives for all candidates](paper-results/search_objectives.csv). |

The [study guide](docs/STATUS.md#check-the-comparisons) explains how to check these tables against the saved results. On Linux, run `sha256sum -c paper-results/SHA256SUMS` from the repository root to verify the downloaded files.

## Run a MetroPT experiment locally

Use Python 3.11 and Poetry 2 on Linux or WSL. Allow several GB for PyTorch and its dependencies, even for a CPU run. From the repository root, install the locked environment and copy the study settings:

```bash
poetry env use python3.11
poetry sync --only main
cp configs/metropt_study_v7.yaml configs/my_metropt.yaml
```

In `configs/my_metropt.yaml`, change `artifacts.study_id` to `my_metropt`. This gives your run its own output directory. Check the configuration before downloading any data:

```bash
poetry run python main.py -c configs/my_metropt.yaml validate-config
```

Download and extract the [MetroPT-3 dataset from UCI](https://doi.org/10.24432/C5VW3R). Put the sensor CSV at `data/metropt_dataset/MetroPT3.csv`, or set `data.input_path` to its location. The loader expects the MetroPT sensor columns and uses the MetroPT failure schedule.

For a first run, try the static Isolation Forest. It works on CPU and uses the same data preparation and warning rules as the neural models:

```bash
poetry run python main.py -c configs/my_metropt.yaml run --workflow iforest_static
```

Open `artifacts/my_metropt/workflows/iforest_static/workflow_summary.json` for the result. To try SAVA itself, first select a network and then train and evaluate it across the operating cycles. The workflow is called `nianetvae_per_maintenance` in the code.

The paper's full search evaluated 4,500 candidates and took about 13 days on Arnes. For a first SAVA experiment, set a smaller budget before starting. For example, in the `search` block, set `n_partitions` and `max_generations` to 1 to try one generation of three candidates. Use a fresh study ID when you change the settings.

```bash
poetry run python main.py -c configs/my_metropt.yaml search
poetry run python main.py -c configs/my_metropt.yaml run --workflow nianetvae_per_maintenance
```

## Run on a cluster

On Arnes we ran the same CLI inside a Singularity image. For your own five-workflow comparison, put your configuration and MetroPT CSV on a shared filesystem. Use the same directory layout as above, with the input path under `data/`. From the repository root, pull the study image once:

```bash
singularity pull sava.sif docker://spartan300/nianet@sha256:c56198fc473e9683c8c459d472be68aa02d599b01f5a5833cd2f09dd41ef5b17
```

Run the following inside a GPU allocation or in your site's GPU batch script. Set a search budget that fits your allocation. The container reads the configuration and sensor data from your checkout and writes results back to `artifacts/`.

```bash
mkdir -p artifacts
singularity exec --nv --cleanenv --pwd /app \
  --bind "$PWD/configs:/app/configs:ro,$PWD/data:/app/data:ro,$PWD/artifacts:/app/artifacts" \
  sava.sif python -m nianetvae.cli -c configs/my_metropt.yaml run-all
```

`run-all` prepares the data, runs the search and all five configured workflows, then writes the comparison and validation report. For the paper's Slurm setup and the four-condition VAE comparison using saved initial weights, see the [study guide](docs/STATUS.md). The [Slurm scripts](slurm_scripts/) contain Arnes-specific paths and scheduler settings.

The Python package is called `nianetvae`. Start in [search](src/nianetvae/search/) for the architecture selection code or [experiments](src/nianetvae/experiments/) to follow a model through one operating cycle.

## Help ⚠️

For questions about SAVA or the results in this repository, contact Sašo Pavlič at [saso.pavlic@student.um.si](mailto:saso.pavlic@student.um.si).

## Acknowledgments 🎓

SAVA was developed under the supervision of doc. dr. Sašo Karakatič at the University of Maribor, Slovenia. We thank Arnes for providing the computing resources used in the study.

## License

**SAVA software: all rights reserved.** To request permission for research or commercial use, contact Sašo Pavlič at [saso.pavlic@student.um.si](mailto:saso.pavlic@student.um.si). See the [software notice](LICENSE) for its scope and earlier grants.

The study uses the MetroPT-3 dataset by N. Davari, B. Veloso, R. Ribeiro and J. Gama. We processed the sensor readings to produce the comparisons in this repository. The dataset is available from [UCI](https://doi.org/10.24432/C5VW3R) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Disclaimer

SAVA is research software provided as is, without warranty. Users are responsible for testing its suitability for their equipment and operating conditions.

## Cite us

If you use SAVA in your research, please cite the study and include the release tag or commit you used.

> Pavlič, S. and Karakatič, S. *Early Warning of Railway Compressor Failures Using an Adaptive Variational Autoencoder with Multi-Objective Architecture Search*. Manuscript in preparation, 2026.

<details>
<summary>Publication citation templates (for completion after publication)</summary>

Fill in the fields in square brackets from the published article and confirm the journal name.

**Plain text**

```text
S. Pavlič and S. Karakatič, “Early Warning of Railway Compressor Failures Using an Adaptive Variational Autoencoder with Multi-Objective Architecture Search,” Mathematics, vol. [VOLUME], no. [ISSUE], Art. no. [ARTICLE NUMBER], [YEAR], doi: [DOI].
```

**BibTeX**

```bibtex
@article{pavlic_sava,
  author  = {Pavlič, Sašo and Karakatič, Sašo},
  title   = {Early Warning of Railway Compressor Failures Using an Adaptive Variational Autoencoder with Multi-Objective Architecture Search},
  journal = {Mathematics},
  year    = {[YEAR]},
  volume  = {[VOLUME]},
  number  = {[ISSUE]},
  eid     = {[ARTICLE NUMBER]},
  doi     = {[DOI]}
}
```

</details>
