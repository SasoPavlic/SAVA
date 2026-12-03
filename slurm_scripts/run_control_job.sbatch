#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/d/hpc/home/sasop/outputs/vae-controls-%x-%j.out
#SBATCH --error=/d/hpc/home/sasop/outputs/vae-controls-%x-%j.err
set -euo pipefail

JOB_MODE="${JOB_MODE:?JOB_MODE is required}"
CONTROL_ROOT="${CONTROL_ROOT:?CONTROL_ROOT must be the isolated v8 execution directory}"
IMAGE_PATH="${IMAGE_PATH:?IMAGE_PATH is required}"
IMAGE_DIGEST="${IMAGE_DIGEST:?IMAGE_DIGEST is required}"
SOURCE_COMMIT="${SOURCE_COMMIT:?SOURCE_COMMIT is required}"
DONOR_ROOT="${DONOR_ROOT:-/d/hpc/home/sasop/NiaNetVAE/artifacts/metropt_controlled_v7}"
CONFIG_PATH="configs/metropt_study_v8.yaml"
[ -f "${IMAGE_PATH}" ]
[ -d "${DONOR_ROOT}" ]
mkdir -p "${CONTROL_ROOT}/artifacts"
cd "${CONTROL_ROOT}"

# The only writable study bind is the isolated extension's artifacts directory.
BIND_MOUNTS="${CONTROL_ROOT}/data:/app/data:ro,${CONTROL_ROOT}/configs:/app/configs:ro,${CONTROL_ROOT}/artifacts:/app/artifacts,${DONOR_ROOT}:/donor:ro"
SIF_SHA256=$(sha256sum "${IMAGE_PATH}" | cut -d ' ' -f 1)
export SINGULARITYENV_NIANET_IMAGE_PATH="${IMAGE_PATH}"
export SINGULARITYENV_NIANET_IMAGE_DIGEST="${IMAGE_DIGEST}"
export SINGULARITYENV_NIANET_SOURCE_COMMIT="${SOURCE_COMMIT}"
export SINGULARITYENV_NIANET_SIF_SHA256="${SIF_SHA256}"
export SINGULARITYENV_NIANET_SLURM_JOB_ID="${SLURM_JOB_ID}"
export SINGULARITYENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export SINGULARITYENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
CLI=(python -m nianetvae.cli --config "${CONFIG_PATH}")
GPU_ARGS=()
if [ "${JOB_MODE}" = workflow ]; then GPU_ARGS=(--nv); fi
run_cli() {
    singularity exec "${GPU_ARGS[@]}" -e --pwd /app -B "${BIND_MOUNTS}" \
        "${IMAGE_PATH}" "${CLI[@]}" "$@"
}
echo "RUN_START job=${SLURM_JOB_ID} mode=${JOB_MODE} image=${IMAGE_PATH} digest=${IMAGE_DIGEST} commit=${SOURCE_COMMIT} sif_sha256=${SIF_SHA256}"
case "${JOB_MODE}" in
    import)
        run_cli prepare
        run_cli import-controls --from-study-root /donor \
            --reference configs/metropt_v7_control_reference.json
        ;;
    workflow)
        [ -n "${WORKFLOW_ID:-}" ]
        run_cli run --workflow "${WORKFLOW_ID}"
        ;;
    evidence)
        run_cli compare
        run_cli validate-study
        run_cli compare-controls --from-study-root /donor
        ;;
    *) echo "Unsupported control mode: ${JOB_MODE}" >&2; exit 1 ;;
esac
echo "RUN_END job=${SLURM_JOB_ID} mode=${JOB_MODE}"
