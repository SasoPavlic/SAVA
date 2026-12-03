"""Explicit import of frozen initial VAE models; never a search migration."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ..artifacts import (
    StudyArtifactStore,
    atomic_write_json,
    read_json,
    sha256_file,
    source_contract_fingerprint,
    utc_now,
)
from ..config import CONTROL_WORKFLOWS, StudyConfig
from ..contracts import ArchitectureSpec, handcrafted_vae_spec
from ..search.migration import _atomic_copy
from ..training.trainer import RecurrentRuntime

DONOR_WORKFLOWS = {
    "nianetvae_static": "nianetvae_per_maintenance",
    "vae_per_maintenance": "vae_static",
}
COMPATIBLE_SECTIONS = (
    "data",
    "preprocessing",
    "training",
    "adaptation",
    "calibration",
    "evaluation",
)


def scientific_source_hashes(root: Path | None = None) -> dict[str, str]:
    """Pin unchanged scientific modules and shared runner policies to frozen v7."""
    root = root or Path(__file__).resolve().parents[1]
    files = sorted(
        {
            p
            for name in ("dataloaders", "models", "training", "evaluation")
            for p in (root / name).glob("**/*.py")
        }
    )
    hashes = {p.relative_to(root).as_posix(): sha256_file(p) for p in files}
    runner = ast.parse((root / "experiments/runner.py").read_text())
    shared = {
        "_local_segments",
        "_split_local_segments",
        "_fit_calibrator",
        "_score_cycle",
        "_cycle_masks",
    }
    for node in ast.walk(runner):
        if isinstance(node, ast.FunctionDef) and node.name in shared:
            hashes[f"runner::{node.name}"] = hashlib.sha256(
                ast.dump(node, include_attributes=False).encode()
            ).hexdigest()
    return hashes


def _same(actual: Any, expected: Any, label: str) -> None:
    # JSON normalization accounts for tuples in resolved dataclasses.
    if json.dumps(actual, sort_keys=True, default=str) != json.dumps(
        expected, sort_keys=True, default=str
    ):
        raise ValueError(f"Control compatibility mismatch: {label}")


def _verified(root: Path, relative: str, expected: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing/unsafe donor artifact: {relative}")
    if not expected or sha256_file(path) != expected:
        raise ValueError(f"Donor artifact hash mismatch: {relative}")
    return path


def import_controls(
    config: StudyConfig,
    prepared: Any,
    store: StudyArtifactStore,
    donor_root: str | Path,
    reference_path: str | Path,
) -> dict[str, Any]:
    """Check every input before writing an import committed by its final manifest."""
    store.assert_initialized(config, prepared)
    if set(config.workflows) != set(CONTROL_WORKFLOWS) or config.search.enabled:
        raise ValueError(
            "Control import requires exactly the two controls and search.enabled=false."
        )
    donor_root = Path(donor_root).resolve()
    if donor_root == store.root.resolve():
        raise ValueError("Control donor and target must differ.")
    reference_path = Path(reference_path)
    reference = read_json(reference_path)
    _same(scientific_source_hashes(), reference["scientific_source_sha256"], "scientific source")
    sources = {
        rel: _verified(donor_root, rel, digest)
        for rel, digest in reference["donor_artifact_sha256"].items()
    }
    donor = read_json(sources["study_manifest.json"])
    validation = read_json(sources["validation_report.json"])
    donor_config = read_json(sources["shared/resolved_config.json"])
    contract = read_json(sources["shared/data_contract.json"])
    selected = read_json(sources["search/selected_architecture.json"])
    search = read_json(sources["search/search_manifest.json"])
    _same(donor["study_id"], reference["donor_study_id"], "donor study id")
    _same(
        donor["source_contract_fingerprint"],
        reference["donor_source_contract_fingerprint"],
        "donor source fingerprint",
    )
    if (
        donor.get("schema_version") != "1.0"
        or donor.get("status") != "validated"
        or validation.get("valid") is not True
        or validation.get("errors")
        or validation.get("study_id") != donor["study_id"]
    ):
        raise ValueError("Control donor must have accepted schema-1.0 validation.")
    current = config.as_dict()
    for section in COMPATIBLE_SECTIONS:
        _same(current[section], donor_config[section], section)
    _same(read_json(store.shared_dir / "data_contract.json"), contract, "full data contract")
    _same(selected["study_id"], donor["study_id"], "selected architecture study")
    _same(
        selected["search_contract_fingerprint"],
        search["search_contract_fingerprint"],
        "selected search contract",
    )
    if (
        search.get("status") != "completed"
        or search["output_sha256"]["selected_architecture"]
        != reference["donor_artifact_sha256"]["search/selected_architecture.json"]
    ):
        raise ValueError("Donor selected architecture is not a verified completed search output.")

    records = {}
    for workflow_id, donor_id in DONOR_WORKFLOWS.items():
        prefix = f"workflows/{donor_id}"
        manifest = read_json(sources[f"{prefix}/run_manifest.json"])
        initial = manifest["cycle_lineage"][0]
        _same(
            initial,
            read_json(sources[f"{prefix}/cycles/cycle_00/cycle_result.json"]),
            f"{donor_id} initial lineage",
        )
        if (
            manifest.get("status") != "completed"
            or initial.get("cycle_id") != 0
            or initial.get("model_status") != "trained_initial"
        ):
            raise ValueError("Donor initial model is not a completed initial fit.")
        for key in (
            "source_contract_fingerprint",
            "data_contract_fingerprint",
            "preprocessing_fingerprint",
            "study_config_fingerprint",
            "study_id",
        ):
            _same(manifest[key], donor[key], f"{donor_id} {key}")
        architecture = ArchitectureSpec.from_dict(manifest["architecture"])
        expected = (
            ArchitectureSpec.from_dict(selected["architecture"])
            if workflow_id == "nianetvae_static"
            else handcrafted_vae_spec(len(prepared.feature_names), config.data.sequence_length)
        )
        _same(architecture.architecture_hash, expected.architecture_hash, "architecture")
        _same(architecture.architecture_hash, initial["architecture_hash"], "initial architecture")
        _same(
            architecture.architecture_hash,
            reference["architecture_hashes"][workflow_id],
            "pinned architecture",
        )
        for key in ("checkpoint", "predictions", "calibration"):
            _same(
                initial[f"{key}_sha256"],
                reference["donor_artifact_sha256"][initial[key]],
                f"{donor_id} {key} identity",
            )
        checkpoint = sources[initial["checkpoint"]]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        _same(payload["architecture"], architecture.as_dict(), "checkpoint architecture")
        _same(payload["training_config"], asdict(config.training), "checkpoint training settings")
        _same(payload["fit_result"], initial["fit_result"], "checkpoint initial fit")
        # Strict state-dict loading checks every parameter name and tensor shape.
        runtime = RecurrentRuntime.load(checkpoint, architecture, config.training)
        if any(not torch.isfinite(v).all() for v in runtime.model.state_dict().values()):
            raise ValueError("Donor checkpoint contains non-finite weights.")
        records[workflow_id] = {
            "donor_workflow_id": donor_id,
            "architecture": architecture.as_dict(),
            "architecture_hash": architecture.architecture_hash,
            "checkpoint": f"control_import/donor/{initial['checkpoint']}",
            "checkpoint_sha256": initial["checkpoint_sha256"],
            "donor_initial_fit": initial["fit_result"],
        }
    with store.exclusive_lock("control-import", timeout_seconds=1.0):
        path = store.root / "control_import/import_manifest.json"
        if path.exists():
            return load_control_import(config, store)
        if any(store.workflow_manifest_path(w).exists() for w in config.workflows):
            raise ValueError("Import must precede all control execution.")
        for relative, source in sources.items():
            _atomic_copy(source, store.root / "control_import/donor" / relative)
        _atomic_copy(reference_path, store.root / "control_import/reference.json")
        manifest = {
            "schema_version": "1.0",
            "execution_mode": "frozen_initial_checkpoint_import",
            "imported_at": utc_now(),
            "study_id": config.artifacts.study_id,
            "study_config_fingerprint": config.fingerprint(),
            "source_contract_fingerprint": source_contract_fingerprint(),
            "donor_study_root": str(donor_root),
            "donor_study_id": donor["study_id"],
            "donor_source_contract_fingerprint": donor["source_contract_fingerprint"],
            "donor_study_config_fingerprint": donor["study_config_fingerprint"],
            "reference_sha256": sha256_file(reference_path),
            "controls": records,
        }
        atomic_write_json(path, manifest)

        def update(study):
            study["control_import"] = {"path": store.relative(path), "sha256": sha256_file(path)}

        store.update_study_manifest(update)
        return manifest


def load_control_import(config: StudyConfig, store: StudyArtifactStore) -> dict[str, Any]:
    study = read_json(store.manifest_path)
    record = study.get("control_import") or {}
    path = _verified(store.root, "control_import/import_manifest.json", record.get("sha256", ""))
    manifest = read_json(path)
    _same(manifest["study_id"], config.artifacts.study_id, "import target id")
    _same(manifest["source_contract_fingerprint"], source_contract_fingerprint(), "import source")
    _same(manifest["study_config_fingerprint"], config.fingerprint(), "import configuration")
    reference = read_json(
        _verified(store.root, "control_import/reference.json", manifest["reference_sha256"])
    )
    _same(scientific_source_hashes(), reference["scientific_source_sha256"], "scientific source")
    for rel, digest in reference["donor_artifact_sha256"].items():
        _verified(store.root / "control_import/donor", rel, digest)
    for workflow_id, record in manifest["controls"].items():
        _verified(store.root, record["checkpoint"], record["checkpoint_sha256"])
        _same(
            record["architecture_hash"],
            reference["architecture_hashes"][workflow_id],
            "import architecture",
        )
    return manifest


def control_record(config: StudyConfig, store: StudyArtifactStore, workflow_id: str) -> dict:
    return load_control_import(config, store)["controls"][workflow_id]


def verify_initial_inference(store: StudyArtifactStore, record: dict, predictions) -> dict:
    """Fail on donor inference incompatibility before any later-cycle update."""
    import numpy as np
    import pandas as pd

    donor = store.root / "control_import/donor"
    manifest = read_json(donor / f"workflows/{record['donor_workflow_id']}/run_manifest.json")
    original = pd.read_csv(
        donor / manifest["cycle_lineage"][0]["predictions"], parse_dates=["timestamp"]
    )
    current = predictions.copy()
    current["timestamp"] = pd.to_datetime(current["timestamp"])
    for column in ("timestamp", "cycle_id", "operation_phase"):
        if not np.array_equal(current[column].to_numpy(), original[column].to_numpy()):
            raise ValueError(f"Initial donor prediction population differs: {column}")
    differences = {}
    for column in ("anomaly_score", "risk_score", "maintenance_risk"):
        a, b = current[column].to_numpy(dtype=float), original[column].to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-7):
            raise ValueError(f"Initial donor inference compatibility failed: {column}")
        differences[column] = float(np.max(np.abs(a - b))) if len(a) else 0.0
    return differences
