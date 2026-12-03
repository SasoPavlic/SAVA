#!/bin/bash
# Dry run by default. Use --submit only after the operator approves this plan.
set -euo pipefail
CONTROL_ROOT="${CONTROL_ROOT:?Set the isolated execution directory}"
IMAGE_PATH="${IMAGE_PATH:?Set the immutable v8 image path}"
IMAGE_DIGEST="${IMAGE_DIGEST:?Set the registry digest used to pull the SIF}"
SOURCE_COMMIT="${SOURCE_COMMIT:?Set the exact image source commit}"
DONOR_ROOT="${DONOR_ROOT:-/d/hpc/home/sasop/NiaNetVAE/artifacts/metropt_controlled_v7}"
WORKER="${CONTROL_ROOT}/slurm_scripts/run_control_job.sbatch"
SUBMIT=false
if [ "${1:-}" = --submit ]; then SUBMIT=true; elif [ "$#" -gt 0 ]; then exit 2; fi
if "${SUBMIT}"; then
    [ -f "${IMAGE_PATH}" ] && [ -f "${WORKER}" ]
    [ -d "${DONOR_ROOT}" ] && [ -f "${CONTROL_ROOT}/configs/metropt_study_v8.yaml" ]
    [ ! -e "${CONTROL_ROOT}/artifacts/metropt_controlled_v7" ]
fi

submit() {
    local name="$1" partition="$2" walltime="$3" dependency="$4" mode="$5" workflow="$6"
    local args=(--parsable --job-name="${name}" --partition="${partition}" --time="${walltime}")
    if [ "${partition}" = gpu ]; then args+=(--gres=gpu:1 --exclude=gwn04,wn211); fi
    if [ -n "${dependency}" ]; then args+=(--dependency="afterok:${dependency}" --kill-on-invalid-dep=yes); fi
    args+=(--export="ALL,CONTROL_ROOT=${CONTROL_ROOT},IMAGE_PATH=${IMAGE_PATH},IMAGE_DIGEST=${IMAGE_DIGEST},SOURCE_COMMIT=${SOURCE_COMMIT},DONOR_ROOT=${DONOR_ROOT},JOB_MODE=${mode},WORKFLOW_ID=${workflow}")
    if "${SUBMIT}"; then sbatch "${args[@]}" "${WORKER}"; else
        printf 'PLAN %s partition=%s walltime=%s cpus=4 memory=16G gpu=%s afterok=%s mode=%s workflow=%s\n' \
            "${name}" "${partition}" "${walltime}" "$([ "${partition}" = gpu ] && echo 1 || echo 0)" \
            "${dependency:-none}" "${mode}" "${workflow:-none}" >&2
        printf '%s\n' "${name}"
    fi
}
import_job=$(submit vae-v8-import all 00:30:00 '' import '')
static_job=$(submit vae-v8-selected-static gpu 02:00:00 "${import_job}" workflow nianetvae_static)
adapted_job=$(submit vae-v8-fixed-adapted gpu 02:00:00 "${import_job}" workflow vae_per_maintenance)
evidence_job=$(submit vae-v8-evidence all 00:45:00 "${static_job}:${adapted_job}" evidence '')
printf 'import=%s\nstatic=%s\nadapted=%s\nevidence=%s\n' \
    "${import_job}" "${static_job}" "${adapted_job}" "${evidence_job}"
