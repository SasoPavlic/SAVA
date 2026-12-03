# NiaNetVAE repository guidance

## Scope

This is the active MetroPT-only controlled-study monorepo. It owns shared data preparation, the workflow and VAE architecture comparisons, fresh NiaNetVAE search and training, evaluation, cross-workflow comparison, and schema-1.0 study artifacts.

The only supported dataset is MetroPT. Do not restore legacy Yahoo, KPI, MSL, SMAP, SMD, UCR, SWAT, WADI, or NAB loaders or configuration paths.

Keep the software notice in `LICENSE`, README and package metadata consistent for future releases. Changes to licensing terms require express authorization from the rights holders.

## Entry points

- `main.py`: checkout-friendly wrapper around `nianetvae.cli`.
- `src/nianetvae/cli.py`: authoritative command-line interface.
- `configs/metropt_study_v7.yaml` and `configs/metropt_study_v8.yaml`: settings for the comparisons in the paper.
- `configs/metropt_study.yaml`, `configs/metropt_study_v3.yaml`: superseded
  study identities, retained for provenance.
- `src/nianetvae/dataloaders/`: shared MetroPT preparation, preprocessing, and sequence construction.
- `src/nianetvae/experiments/runner.py`: controlled workflow execution.
- `src/nianetvae/search/engine.py`: cycle-0 NSGA-III search.
- `src/nianetvae/artifacts.py`: schema-1.0 artifact and validation contract.
- `slurm_scripts/`: production HPC orchestration.

## Paper evidence

Use the [study guide](docs/STATUS.md) for the configurations, accepted results, validation and execution records. Keep the exported result files and stored workflow identifiers intact. Cite the software release for the study as a whole.

## HPC execution

Production `search`, `run`, and `run-all` workloads execute on the Arnes SLURM
cluster. They never run on a login node or a local IDE.

### Connection

The agent cannot open the connection: the key is passphrase-protected and login
requires an interactive OTP. The operator opens one SSH master, and the agent
reuses it read-only.

```powershell
wsl ssh -fMN arnes-hpc
```

```bash
wsl ssh -O check arnes-hpc
wsl ssh -o BatchMode=yes arnes-hpc hostname
```

`arnes-hpc` is a WSL SSH alias for `hpc-login4.arnes.si` with `ControlMaster
auto` and `ControlPersist 8h`. This repository contains no key, passphrase, OTP
seed, or OTP code. Quote remote commands carefully; prefer writing a script
locally and piping it over `ssh` instead of nesting quotes.

- Repository checkout: `/d/hpc/home/sasop/NiaNetVAE`
- SLURM logs: `/d/hpc/home/sasop/outputs`
- Images: `/d/hpc/home/sasop/images`

### Code runs from the image, not the checkout

Jobs execute `nianetvae` from inside the Singularity image
(`/opt/conda/lib/python3.11/site-packages/nianetvae`). Only `data/`, `configs/`,
and `artifacts/` are bind-mounted from the checkout. **Editing Python in the HPC
checkout changes nothing at run time.**

Images are named per commit, built from `Dockerfile` and pulled by digest:

```bash
docker build -t spartan300/nianet:<short-sha> .
docker push spartan300/nianet:<short-sha>
singularity pull --force /d/hpc/home/sasop/images/nianet-<short-sha>.sif \
    docker://spartan300/nianet@sha256:<digest>
```

Pull by digest, not by tag, so the SIF provably corresponds to the commit.
`IMAGE_PATH` must always be passed explicitly; the sbatch default does not exist.

### Search-runtime fingerprint gate

`migrate-search` imports a completed architecture search only when the donor and
target search runtimes are byte-identical. Before submitting a migrated study,
verify the fingerprint **inside the target image**:

```bash
singularity exec -e --pwd /app <image.sif> \
    python -m nianetvae.cli fingerprint-search-runtime
```

It must equal the donor's recorded `donor_search_runtime_fingerprint`. If it
differs, migration fails and a fresh multi-day search is required.

Files matched by `SEARCH_RUNTIME_PATTERNS` in `src/nianetvae/search/migration.py`
(`config.py`, `contracts.py`, `dataloaders/**`, `evaluation/calibration.py`,
`evaluation/risk.py`, `models/**`, most of `search/**`, `training/**`) change that
fingerprint. When a defect can be corrected outside that set — for example in
`artifacts.py` or `experiments/runner.py` — prefer the outside fix and keep the
migrated search valid.

Note that `source_contract_fingerprint` hashes **every** `.py` file in the
package and is re-checked by `assert_initialized` on every command. Any source
change therefore makes an existing study unresumable and requires a new
`study_id`, independent of the search-runtime question.

### Submission

Follow the workflow-specific inputs and scheduling instructions in the [study guide](docs/STATUS.md). Submit jobs only with author approval.

## Research knowledge base

Use the configured `kvaltko-wiki` MCP server for all Outline reads and updates
to the `PhD` collection. The previous direct Outline API token has been revoked;
do not use direct bearer-token API calls or restore that token.


## Validation

Run formatting, Ruff, the full pytest suite, configuration validation, and `validate-study` for completed evidence. Production search and training belong on Slurm, not a local IDE or login node.

Artifact schema is `1.0`. A study is immutable by `study_id`; change the ID after any input, controlled constant, contract, or source change. Do not accept historical schema-v2 artifacts or bypass source/config/data fingerprint failures.
