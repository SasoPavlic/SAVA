"""Export the four VAE conditions without relabelling accepted donor results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts import (
    StudyArtifactStore,
    atomic_write_csv,
    atomic_write_json,
    read_json,
    sha256_file,
)
from ..config import CONTROL_WORKFLOWS, StudyConfig
from .control_validation import verify_saved_evaluation
from .controls import _same, _verified, load_control_import

CONDITIONS = (
    ("vae_static", "Fixed VAE, static", "v7"),
    ("vae_per_maintenance", "Fixed VAE, adapted", "v8"),
    ("nianetvae_static", "Selected VAE, static", "v8"),
    ("nianetvae_per_maintenance", "Selected VAE, adapted", "v7"),
)
METRICS = (
    "recall",
    "coverage_percent",
    "alarm_islands",
    "far_per_day",
    "precision",
    "f1",
    "ttd_minutes",
)


def export_control_comparison(
    config: StudyConfig, prepared, store: StudyArtifactStore, donor_root: str | Path
) -> dict:
    store.assert_initialized(config, prepared)
    imported = load_control_import(config, store)
    validation = read_json(store.root / "validation_report.json")
    if validation.get("valid") is not True or validation.get("errors"):
        raise ValueError("Validate both controls before exporting a combined comparison.")
    _same(validation["expected_workflows"], list(CONTROL_WORKFLOWS), "validated control set")
    donor_root = Path(donor_root).resolve()
    reference = read_json(store.root / "control_import/reference.json")
    for relative, digest in reference["donor_artifact_sha256"].items():
        _verified(donor_root, relative, digest)
    _same(
        read_json(donor_root / "shared/data_contract.json"),
        read_json(store.shared_dir / "data_contract.json"),
        "comparison data contract",
    )
    donor_store = StudyArtifactStore(donor_root.parent, donor_root.name)
    rows, events, provenance = [], {}, {}
    for workflow, label, origin in CONDITIONS:
        source = donor_store if origin == "v7" else store
        manifest_path = source.workflow_manifest_path(workflow)
        manifest = read_json(manifest_path)
        if origin == "v8":
            _same(
                sha256_file(manifest_path),
                validation["validated_run_manifest_sha256"][workflow],
                "validated control manifest",
            )
        if manifest["status"] != "completed":
            raise ValueError(f"Incomplete comparison source: {workflow}")
        for output, relative in manifest["outputs"].items():
            _verified(source.root, relative, manifest["output_sha256"][output])
        for cycle in manifest["cycle_lineage"]:
            for key in ("checkpoint", "predictions", "calibration"):
                _verified(source.root, cycle[key], cycle[f"{key}_sha256"])
        checked = verify_saved_evaluation(config, prepared, source, workflow)
        events[workflow] = checked["events"]
        summary = read_json(source.workflow_dir(workflow) / "workflow_summary.json")
        metrics = read_json(source.workflow_dir(workflow) / "event_metrics.json")
        rows.append(
            {
                "condition": label,
                "study_id": manifest["study_id"],
                "execution": "accepted_original_result" if origin == "v7" else "new_control",
                **summary,
                "failures": summary["tp"] + summary["fn"],
                "median_warning_minutes": metrics["ttd"]["median_ttd"],
                "detected_event_ids": ",".join(
                    e["event_id"] for e in events[workflow] if e["detected"]
                ),
                "warning_event_ids": ",".join(
                    e["event_id"] for e in events[workflow] if e["ttd_detected"]
                ),
            }
        )
        provenance[workflow] = {
            "study_id": manifest["study_id"],
            "study_root": str(source.root),
            "source_contract_fingerprint": manifest["source_contract_fingerprint"],
            "study_config_fingerprint": manifest["study_config_fingerprint"],
            "run_manifest_sha256": sha256_file(manifest_path),
            "output_sha256": manifest["output_sha256"],
            "initial_checkpoint_sha256": manifest["cycle_lineage"][0]["checkpoint_sha256"],
            "architecture": manifest["architecture"],
        }
    by_id = {row["workflow_id"]: row for row in rows}
    pairs = (
        ("Fixed architecture: adaptation", "vae_static", "vae_per_maintenance"),
        ("Selected architecture: adaptation", "nianetvae_static", "nianetvae_per_maintenance"),
        ("Static policy: architecture", "vae_static", "nianetvae_static"),
        ("Adapted policy: architecture", "vae_per_maintenance", "nianetvae_per_maintenance"),
    )
    deltas = []
    for label, left, right in pairs:
        a, b = by_id[left], by_id[right]
        common = [
            (x, y)
            for x, y in zip(events[left], events[right], strict=True)
            if x["detected"]
            and y["detected"]
            and x["lead_minutes"] is not None
            and y["lead_minutes"] is not None
        ]
        deltas.append(
            {
                "comparison": label,
                "from": left,
                "to": right,
                **{
                    f"delta_{key}": b[key] - a[key]
                    if a[key] is not None and b[key] is not None
                    else None
                    for key in METRICS
                },
                "delta_detected_failures": b["tp"] - a["tp"],
                "same_detected_failure_set": a["detected_event_ids"] == b["detected_event_ids"],
                "common_detected_failures": len(common),
                "mean_warning_delta_common_failures_minutes": float(
                    np.mean([y["lead_minutes"] - x["lead_minutes"] for x, y in common])
                )
                if common
                else None,
            }
        )
    output = store.comparison_dir / "vae_controls"
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(output / "conditions.csv", pd.DataFrame(rows))
    atomic_write_csv(output / "contrasts.csv", pd.DataFrame(deltas))
    atomic_write_json(output / "event_outcomes.json", events)
    export = {
        "schema_version": "1.0",
        "donor_study_id": imported["donor_study_id"],
        "extension_study_id": config.artifacts.study_id,
        "conditions": rows,
        "contrasts": deltas,
        "source_artifacts": provenance,
        "validation_report_sha256": sha256_file(store.root / "validation_report.json"),
        "donor_validation_report_sha256": sha256_file(donor_root / "validation_report.json"),
        "donor_reference_sha256": imported["reference_sha256"],
        "data_contract_sha256": sha256_file(store.shared_dir / "data_contract.json"),
        "interpretation_boundary": (
            "One existing seed and settings; selected architecture plus its "
            "initial fit. No universal search superiority claim."
        ),
        "warning_time_note": (
            "Means condition on each workflow's detected warning set, which can "
            "differ. Common-event contrasts are descriptive."
        ),
        "threshold_note": (
            "Each condition selects its own retrospective threshold under the frozen v7 rule."
        ),
    }
    atomic_write_json(output / "comparison.json", export)
    headings = [
        "Condition",
        "Study",
        "Detected",
        "Recall",
        "Coverage %",
        "Episodes",
        "FAR/day",
        "Precision",
        "F1",
        "Mean warning min",
        "Median warning min",
        "Threshold",
        "Selection",
    ]
    formatted = []
    for row in rows:

        def number(value, digits):
            return f"{value:.{digits}f}" if value is not None else "--"

        formatted.append(
            [
                row["condition"],
                row["study_id"],
                f"{row['tp']}/{row['failures']}",
                number(row["recall"], 4),
                number(row["coverage_percent"], 2),
                str(row["alarm_islands"]),
                number(row["far_per_day"], 3),
                number(row["precision"], 4),
                number(row["f1"], 4),
                number(row["ttd_minutes"], 2),
                number(row["median_warning_minutes"], 2),
                number(row["maintenance_risk_theta"], 4),
                row["selection_mode"],
            ]
        )
    markdown = [
        "# Four VAE conditions",
        "",
        "Generated from saved, checked artifacts. Original v7 results retain their study identity.",
        "",
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] * len(headings)) + "|",
    ]
    markdown.extend("| " + " | ".join(row) + " |" for row in formatted)
    markdown.extend(
        [
            "",
            export["warning_time_note"],
            "",
            export["threshold_note"],
            "",
            export["interpretation_boundary"],
            "",
            "All failures remain in the denominator, including windows without observations.",
            "",
        ]
    )
    (output / "conditions.md").write_text("\n".join(markdown))
    # Small standalone table, ready for later manuscript integration.
    indices = [0, 2, 3, 4, 5, 6, 7, 8, 9]
    tex = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\hline",
        " & ".join(headings[i].replace("%", r"\%") for i in indices) + r" \\",
        r"\hline",
    ]
    tex.extend(" & ".join(row[i] for i in indices) + r" \\" for row in formatted)
    tex.extend(
        [
            r"\hline",
            r"\end{tabular}",
            "% Warning means condition on potentially different detected failure sets.",
            "",
        ]
    )
    (output / "conditions.tex").write_text("\n".join(tex))
    atomic_write_json(
        output / "export_manifest.json",
        {
            "schema_version": "1.0",
            "study_id": config.artifacts.study_id,
            "outputs": {
                p.name: sha256_file(p)
                for p in sorted(output.iterdir())
                if p.is_file() and p.name != "export_manifest.json"
            },
        },
    )
    return {"output_directory": str(output), "conditions": rows, "contrasts": deltas}
