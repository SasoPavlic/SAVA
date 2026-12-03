from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from nianetvae.artifacts import StudyArtifactStore, atomic_write_json, read_json, sha256_file
from nianetvae.config import CONTROL_WORKFLOWS, load_study_config
from nianetvae.contracts import ArchitectureSpec, WorkflowSpec, handcrafted_vae_spec
from nianetvae.dataloaders.metropt import prepare_metropt
from nianetvae.experiments import WorkflowRunner, build_comparison
from nianetvae.experiments.control_validation import validate_controls
from nianetvae.experiments.controls import (
    DONOR_WORKFLOWS,
    import_controls,
    scientific_source_hashes,
)
from nianetvae.search.engine import SearchEngine
from nianetvae.training.trainer import RecurrentRuntime

from .helpers import synthetic_config


def reference_for(root, output):
    files = [
        "study_manifest.json",
        "validation_report.json",
        "shared/resolved_config.json",
        "shared/data_contract.json",
        "search/selected_architecture.json",
        "search/search_manifest.json",
    ]
    architectures = {}
    for workflow, donor in DONOR_WORKFLOWS.items():
        prefix = f"workflows/{donor}"
        manifest = read_json(root / prefix / "run_manifest.json")
        initial = manifest["cycle_lineage"][0]
        files.extend(
            [
                f"{prefix}/run_manifest.json",
                f"{prefix}/cycles/cycle_00/cycle_result.json",
                *(initial[k] for k in ("checkpoint", "predictions", "calibration")),
            ]
        )
        architectures[workflow] = initial["architecture_hash"]
    study = read_json(root / "study_manifest.json")
    atomic_write_json(
        output,
        {
            "schema_version": "1.0",
            "donor_study_id": study["study_id"],
            "donor_source_contract_fingerprint": study["source_contract_fingerprint"],
            "scientific_source_sha256": scientific_source_hashes(),
            "architecture_hashes": architectures,
            "donor_artifact_sha256": {f: sha256_file(root / f) for f in files},
        },
    )


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp("controls")
    config = synthetic_config(root, workflows=("vae_static", "nianetvae_per_maintenance"))
    config = replace(
        config,
        data=replace(
            config.data,
            failure_merge_gap_minutes=0,
            maintenance_windows=(
                config.data.maintenance_windows[0],
                ("2020-01-01 04:11:00", "2020-01-01 04:20:00", "#empty", "high"),
                config.data.maintenance_windows[1],
            ),
        ),
    )
    prepared = prepare_metropt(config.data, config.preprocessing.policy)
    donor = StudyArtifactStore.from_config(config)
    donor.initialize(config, prepared, repository=root)
    donor.save_prepared_cache(prepared)
    SearchEngine(config, prepared, donor).run()
    runner = WorkflowRunner(config, prepared, donor)
    for workflow in config.workflows:
        runner.run_workflow(workflow)
    build_comparison(config, donor)
    donor.validate_study(config.workflows)
    reference = root / "reference.json"
    reference_for(donor.root, reference)
    target_config = replace(
        config,
        workflows=CONTROL_WORKFLOWS,
        search=replace(config.search, enabled=False),
        artifacts=replace(config.artifacts, study_id="synthetic_controls"),
    )
    target = StudyArtifactStore.from_config(target_config)
    target.initialize(target_config, prepared, repository=root)
    target.save_prepared_cache(prepared)
    import_controls(target_config, prepared, target, donor.root, reference)
    runner = WorkflowRunner(target_config, prepared, target)
    for workflow in CONTROL_WORKFLOWS:
        runner.run_workflow(workflow)
    build_comparison(target_config, target)
    return config, target_config, prepared, donor, target, reference


def test_architecture_selection_and_import_identity(completed):
    _, config, prepared, donor, target, _ = completed
    runner = WorkflowRunner(config, prepared, target)
    imported = read_json(target.root / "control_import/import_manifest.json")
    for workflow, donor_id in DONOR_WORKFLOWS.items():
        actual = runner._architecture(WorkflowSpec.from_id(workflow))
        original = read_json(donor.workflow_manifest_path(donor_id))
        assert (
            actual.architecture_hash
            == ArchitectureSpec.from_dict(original["architecture"]).architecture_hash
        )
        initial = original["cycle_lineage"][0]
        assert (
            sha256_file(target.root / imported["controls"][workflow]["checkpoint"])
            == initial["checkpoint_sha256"]
        )
    fixed = runner._architecture(WorkflowSpec.from_id("vae_per_maintenance"))
    selected = runner._architecture(WorkflowSpec.from_id("nianetvae_static"))
    assert fixed == handcrafted_vae_spec(len(prepared.feature_names), config.data.sequence_length)
    assert selected.source == "nsga3"
    assert fixed.architecture_hash != selected.architecture_hash


def test_static_weights_and_finetuning_lineage(completed):
    _, config, prepared, _, target, _ = completed
    checked = validate_controls(target, CONTROL_WORKFLOWS)
    static = read_json(target.workflow_manifest_path("nianetvae_static"))["cycle_lineage"]
    adapted = read_json(target.workflow_manifest_path("vae_per_maintenance"))["cycle_lineage"]
    assert len({r["checkpoint_sha256"] for r in static}) == 1
    assert static[0]["model_status"] == adapted[0]["model_status"] == "imported_initial"
    assert adapted[1]["model_status"] == "alias_no_trainable_local_window"
    assert adapted[1]["checkpoint_sha256"] == adapted[0]["checkpoint_sha256"]
    assert adapted[2]["parent_checkpoint_sha256"] == adapted[1]["checkpoint_sha256"]
    assert adapted[2]["checkpoint_sha256"] != adapted[1]["checkpoint_sha256"]
    assert checked["vae_per_maintenance"]["changed_weight_cycles"] == [2, 3]
    # A failure with no warning observations stays in the denominator.
    for workflow in CONTROL_WORKFLOWS:
        metrics = read_json(target.workflow_dir(workflow) / "event_metrics.json")
        assert metrics["event_scores"]["tp"] + metrics["event_scores"]["fn"] == 3
        assert len(checked[workflow]["events"]) == 3
    assert target.validate_study(config.workflows)["valid"] is True
    assert sum(r["prediction_count"] for r in static) == int(prepared.evaluation_mask.sum())


def test_imported_checkpoint_loads_without_retraining(completed, monkeypatch):
    _, config, prepared, _, target, _ = completed

    def fail(*args, **kwargs):
        raise AssertionError("Initial training must never run for a control")

    monkeypatch.setattr(WorkflowRunner, "_train_initial", fail)
    runner = WorkflowRunner(config, prepared, target)
    for workflow in CONTROL_WORKFLOWS:
        spec = WorkflowSpec.from_id(workflow)
        architecture = runner._architecture(spec)
        runtime, status, _, fit, _ = runner._runtime_for_cycle(
            spec, architecture, prepared.cycles[0], None
        )
        assert isinstance(runtime, RecurrentRuntime)
        assert status == "imported_initial" and fit is None
        payload = torch.load(
            target.root
            / read_json(target.workflow_manifest_path(workflow))["cycle_lineage"][0]["checkpoint"],
            weights_only=False,
        )
        assert all(
            torch.equal(v, payload["model_state_dict"][k])
            for k, v in runtime.model.state_dict().items()
        )


def test_import_rejects_changed_policy_and_donor_bytes(completed, tmp_path):
    _, config, prepared, donor, _, reference = completed
    config = replace(
        config,
        artifacts=replace(config.artifacts, root=str(tmp_path), study_id="bad_policy"),
        adaptation=replace(config.adaptation, baseline_replay_fraction=0.4),
    )
    store = StudyArtifactStore.from_config(config)
    store.initialize(config, prepared, repository=tmp_path)
    with pytest.raises(ValueError, match="adaptation"):
        import_controls(config, prepared, store, donor.root, reference)
    corrupt = tmp_path / "donor"
    shutil.copytree(donor.root, corrupt)
    checkpoint = corrupt / "workflows/vae_static/models/cycle_00.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="Donor artifact hash mismatch"):
        import_controls(config, prepared, store, corrupt, reference)
    assert not (store.root / "control_import/import_manifest.json").exists()


def test_validation_rejects_broken_parent_and_metrics(completed, tmp_path):
    _, config, _, _, target, _ = completed
    clone_root = tmp_path / "copy"
    shutil.copytree(target.root, clone_root)
    store = StudyArtifactStore(tmp_path, "copy")
    path = store.workflow_manifest_path("vae_per_maintenance")
    manifest = read_json(path)
    manifest["cycle_lineage"][2]["parent_checkpoint_sha256"] = "wrong"
    atomic_write_json(path, manifest)
    with pytest.raises(ValueError, match="parent checkpoint hash"):
        store.validate_study(config.workflows)
    shutil.copyfile(target.workflow_manifest_path("vae_per_maintenance"), path)
    path = store.workflow_dir("vae_per_maintenance") / "event_metrics.json"
    metrics = read_json(path)
    metrics["event_scores"]["recall"] = 0.1234
    atomic_write_json(path, metrics)
    with pytest.raises(ValueError, match="Saved metric differs"):
        store.validate_study(config.workflows)


def test_production_control_configuration_preserves_v7_science():
    root = Path(__file__).resolve().parents[1]
    before = load_study_config(root / "configs/metropt_study_v7.yaml")
    after = load_study_config(root / "configs/metropt_study_v8.yaml")
    for section in ("data", "preprocessing", "training", "adaptation", "calibration", "evaluation"):
        assert getattr(before, section) == getattr(after, section)
    assert after.workflows == CONTROL_WORKFLOWS
    assert after.search.enabled is False
    assert after.artifacts.study_id == "metropt_controlled_v8"
    reference = read_json(root / "configs/metropt_v7_control_reference.json")
    assert scientific_source_hashes() == reference["scientific_source_sha256"]
    assert (
        before.fingerprint() == "0489691458e03e6e13081ab7a86d360d728a3a031a0a59d40e2f693625e0ccdc"
    )


def test_four_condition_export_preserves_donor_provenance(completed):
    from nianetvae.experiments.control_comparison import export_control_comparison

    _, config, prepared, donor, target, _ = completed
    target.validate_study(config.workflows)
    hashes_before = {str(p): sha256_file(p) for p in donor.root.rglob("*") if p.is_file()}
    output = export_control_comparison(config, prepared, target, donor.root)
    assert len(output["conditions"]) == len(output["contrasts"]) == 4
    rows = {r["workflow_id"]: r for r in output["conditions"]}
    assert rows["vae_static"]["study_id"] == "synthetic_v1"
    assert rows["vae_static"]["execution"] == "accepted_original_result"
    assert rows["vae_per_maintenance"]["study_id"] == "synthetic_controls"
    assert rows["vae_per_maintenance"]["execution"] == "new_control"
    assert all(r["failures"] == 3 for r in rows.values())
    assert hashes_before == {str(p): sha256_file(p) for p in donor.root.rglob("*") if p.is_file()}
    export = read_json(target.comparison_dir / "vae_controls/comparison.json")
    assert len(export["source_artifacts"]) == 4
    assert (target.comparison_dir / "vae_controls/conditions.tex").is_file()


def test_finetune_calls_shared_policy_and_short_window_fallback(completed, monkeypatch):
    _, config, prepared, _, target, _ = completed
    runner = WorkflowRunner(config, prepared, target)
    spec = WorkflowSpec.from_id("vae_per_maintenance")
    architecture = runner._architecture(spec)
    predecessor = read_json(target.workflow_manifest_path(spec.workflow_id))["cycle_lineage"][1]
    original = RecurrentRuntime.fine_tune
    calls = []

    def capture(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(RecurrentRuntime, "fine_tune", capture)
    runner._runtime_for_cycle(spec, architecture, prepared.cycles[2], predecessor)
    assert calls[0]["baseline_replay_fraction"] == config.adaptation.baseline_replay_fraction
    assert calls[0]["learning_rate_scale"] == config.adaptation.learning_rate_scale
    assert calls[0]["early_stopping"] is True
    assert calls[0]["local_validation_segments"]
    monkeypatch.setattr(
        runner,
        "_local_segments",
        lambda cycle: [prepared.scaled_features.iloc[200 : 200 + config.data.sequence_length]],
    )
    _, status, effective, fit, policy = runner._runtime_for_cycle(
        spec, architecture, prepared.cycles[2], predecessor
    )
    assert status == "fine_tuned" and effective == 2
    assert calls[1]["early_stopping"] is False
    assert calls[1]["min_epochs"] == calls[1]["max_epochs"] == config.adaptation.min_epochs
    assert calls[1]["local_validation_segments"] == []
    assert policy["short_local_fallback_applied"] is True
    assert fit.validation_windows == 0
