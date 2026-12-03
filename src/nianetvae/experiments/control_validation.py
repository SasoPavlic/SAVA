"""Scientific checks for the declared controls and saved prediction metrics."""

from __future__ import annotations

from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..artifacts import StudyArtifactStore, read_json, sha256_file
from ..config import load_study_config
from ..contracts import ArchitectureSpec
from ..evaluation.event import alarm_intervals, evaluate_maintenance_prediction
from ..evaluation.islands import analyze_alarm_islands
from ..evaluation.risk import (
    build_segmented_maintenance_risk,
    evaluate_risk_thresholds,
    select_operating_point,
)
from .controls import _same, load_control_import, verify_initial_inference


def assert_equivalent(actual: Any, expected: Any, label: str) -> None:
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Saved metric fields differ: {label}")
        for key in actual:
            assert_equivalent(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f"Saved metric lengths differ: {label}")
        for a, b in zip(actual, expected, strict=True):
            assert_equivalent(a, b, label)
    elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True):
            raise ValueError(f"Saved metric differs: {label}")
    elif expected is None and isinstance(actual, float) and not np.isfinite(actual):
        return
    elif actual != expected:
        raise ValueError(f"Saved metric differs: {label}")


def verify_saved_evaluation(config, prepared, store, workflow_id) -> dict:
    """Rebuild thresholds, alarms, events and summaries from saved predictions."""
    from .runner import _workflow_summary

    directory = store.workflow_dir(workflow_id)
    predictions = pd.read_csv(directory / "predictions.csv", parse_dates=["timestamp"])
    index = pd.DatetimeIndex(predictions["timestamp"])
    if not index.equals(prepared.evaluation_mask[prepared.evaluation_mask].index):
        raise ValueError("Saved predictions differ from the shared evaluation timestamps.")
    numeric = predictions[["anomaly_score", "risk_score", "maintenance_risk"]]
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Predictions contain non-finite scores.")
    risk = pd.Series(np.nan, index=prepared.scaled_features.index, dtype=float)
    risk.loc[index] = predictions["maintenance_risk"].to_numpy()
    sweep = evaluate_risk_thresholds(
        risk, prepared.events, eval_mask=prepared.evaluation_mask, config=config.evaluation
    )
    selected = select_operating_point(sweep, config.evaluation)
    assert_equivalent(
        selected, read_json(directory / "selected_operating_point.json"), "threshold selection"
    )
    saved_sweep = pd.read_csv(directory / "theta_sweep_maintenance_risk.csv")
    assert_equivalent(pd.DataFrame(sweep).to_dict("list"), saved_sweep.to_dict("list"), "sweep")
    alarm = (risk >= selected["maintenance_risk_theta"]) & prepared.evaluation_mask
    if not np.array_equal(predictions["alarm"].to_numpy(), alarm.loc[index].to_numpy()):
        raise ValueError("Saved alarms differ from selected-threshold predictions.")
    metrics = evaluate_maintenance_prediction(
        alarm,
        prepared.events,
        config.evaluation.fixed_lead_minutes,
        method_name=workflow_id,
        eval_mask=prepared.evaluation_mask,
        lead_step_minutes=config.evaluation.lead_step_minutes,
        sensitivity_leads=config.evaluation.sensitivity_leads,
    )
    assert_equivalent(metrics, read_json(directory / "event_metrics.json"), "event metrics")
    islands, summary = analyze_alarm_islands(
        alarm,
        prepared.events,
        early_warning_minutes=config.evaluation.fixed_lead_minutes,
        eval_mask=prepared.evaluation_mask,
    )
    saved = pd.read_csv(directory / "alarm_islands.csv") if not islands.empty else pd.DataFrame()
    if not islands.empty:
        pd.testing.assert_frame_equal(
            pd.read_csv(StringIO(islands.to_csv(index=False))),
            saved,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )
    elif (directory / "alarm_islands.csv").read_text().strip():
        raise ValueError("Unexpected saved alarm episodes.")
    assert_equivalent(summary, read_json(directory / "alarm_island_summary.json"), "island summary")
    assert_equivalent(
        _workflow_summary(workflow_id, selected, metrics, summary),
        read_json(directory / "workflow_summary.json"),
        "workflow summary",
    )
    if metrics["event_scores"]["tp"] + metrics["event_scores"]["fn"] != len(prepared.events):
        raise ValueError("Failure denominator changed.")
    event_rows = []
    episodes = alarm_intervals(alarm)
    used = set()
    for event in prepared.events:
        start = pd.Timestamp(event.start)
        warning = alarm.loc[
            start - pd.Timedelta(minutes=config.evaluation.fixed_lead_minutes) : start
        ]
        hits = warning[warning]
        matched = next(
            (
                i
                for i, (left, right) in enumerate(episodes)
                if i not in used
                and left <= start
                and right >= start - pd.Timedelta(minutes=config.evaluation.fixed_lead_minutes)
            ),
            None,
        )
        if matched is not None:
            used.add(matched)
        event_rows.append(
            {
                "event_id": event.event_id,
                "start": str(start),
                "observations": int(prepared.evaluation_mask.reindex(warning.index).sum()),
                "detected": matched is not None,
                "matched_episode_id": matched + 1 if matched is not None else None,
                "ttd_detected": not hits.empty,
                "lead_minutes": (
                    (start - hits.index[0]).total_seconds() / 60 if not hits.empty else None
                ),
            }
        )
    return {
        "workflow_id": workflow_id,
        "events": event_rows,
        "metrics_recomputed": True,
        "threshold_reselected": True,
    }


def validate_controls(store: StudyArtifactStore, expected: tuple[str, ...]) -> dict:
    config = load_study_config(store.shared_dir / "resolved_config.json")
    prepared = store.load_prepared_cache()
    store.assert_initialized(config, prepared)
    imported = load_control_import(config, store)
    donor_root = store.root / "control_import/donor"
    results = {}
    for workflow_id in expected:
        record = imported["controls"][workflow_id]
        manifest = read_json(store.workflow_manifest_path(workflow_id))
        _same(manifest["architecture"], record["architecture"], "control architecture")
        lineage = manifest["cycle_lineage"]
        _same([r["cycle_id"] for r in lineage], list(range(len(prepared.cycles))), "cycle order")
        adaptive_policy = read_json(
            donor_root / "workflows/nianetvae_per_maintenance/run_manifest.json"
        )["cycle_lineage"]
        if lineage[0]["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Initial checkpoint identity changed.")
        if lineage[0]["model_status"] != "imported_initial" or lineage[0]["fit_result"] is not None:
            raise ValueError("Imported initial fit must not be described as new training.")
        initial_predictions = pd.read_csv(store.root / lineage[0]["predictions"])
        differences = verify_initial_inference(store, record, initial_predictions)
        changes = []
        cycle_frames = []
        initial_calibration = None
        previous = None
        for cycle, result in zip(prepared.cycles, lineage, strict=True):
            path = store.root / result["checkpoint"]
            payload = torch.load(path, map_location="cpu", weights_only=False)
            _same(payload["architecture_hash"], record["architecture_hash"], "saved architecture")
            _same(
                ArchitectureSpec.from_dict(payload["architecture"]).architecture_hash,
                record["architecture_hash"],
                "saved architecture parameters",
            )
            if result["architecture_hash"] != record["architecture_hash"]:
                raise ValueError("Cycle architecture changed.")
            if previous is not None:
                _same(result["parent_checkpoint"], previous["checkpoint"], "parent checkpoint")
                _same(
                    result["parent_checkpoint_sha256"],
                    previous["checkpoint_sha256"],
                    "parent checkpoint hash",
                )
                if workflow_id == "nianetvae_static":
                    _same(
                        result["checkpoint_sha256"], record["checkpoint_sha256"], "static weights"
                    )
                    _same(result["model_status"], "reused_static", "static status")
                    _same(result["effective_model_cycle"], 0, "static model cycle")
                    _same(result["fit_result"], None, "static fit")
                else:
                    expected_status = (
                        "fine_tuned" if cycle.update_possible else "alias_no_trainable_local_window"
                    )
                    _same(result["model_status"], expected_status, "update status")
                    _same(
                        result["training_policy"],
                        adaptive_policy[cycle.cycle_id]["training_policy"],
                        "v7 fine-tuning policy",
                    )
                    effective = (
                        cycle.cycle_id
                        if cycle.update_possible
                        else previous["effective_model_cycle"]
                    )
                    _same(result["effective_model_cycle"], effective, "effective cycle")
                    if cycle.update_possible:
                        parent = torch.load(
                            store.root / previous["checkpoint"],
                            map_location="cpu",
                            weights_only=False,
                        )["model_state_dict"]
                        changed = any(
                            not torch.equal(v, parent[k])
                            for k, v in payload["model_state_dict"].items()
                        )
                        if not changed:
                            raise ValueError("Fine-tuned checkpoint has no changed parameters.")
                        changes.append(cycle.cycle_id)
                        policy, fit = result["training_policy"], result["fit_result"]
                        _same(
                            fit["training_windows"],
                            policy["local_train_windows"] + policy["baseline_replay_windows"],
                            "fine-tuning windows",
                        )
                        _same(
                            fit["validation_windows"],
                            policy["local_validation_windows"],
                            "validation windows",
                        )
                        assert_equivalent(payload["fit_result"], fit, "saved fit")
                    else:
                        _same(
                            result["checkpoint_sha256"],
                            previous["checkpoint_sha256"],
                            "alias weights",
                        )
                        _same(result["fit_result"], None, "alias fit")
            actual_result = read_json(
                store.workflow_dir(workflow_id)
                / f"cycles/cycle_{cycle.cycle_id:02d}/cycle_result.json"
            )
            _same(actual_result, result, "cycle result and final lineage")
            calibration = read_json(store.root / result["calibration"])
            if initial_calibration is None:
                initial_calibration = calibration
            elif workflow_id == "nianetvae_static":
                _same(calibration, initial_calibration, "static calibration")
            # Risk is reset by cycle and cannot bridge excluded telemetry gaps.
            frame = pd.read_csv(store.root / result["predictions"], parse_dates=["timestamp"])
            cycle_frames.append(frame)
            scores = pd.Series(
                frame["risk_score"].to_numpy(), index=pd.DatetimeIndex(frame["timestamp"])
            )
            rebuilt = build_segmented_maintenance_risk(
                scores,
                [pd.Series(True, index=scores.index)],
                exceedance_quantile=config.calibration.exceedance_quantile,
                risk_window_minutes=config.evaluation.risk_window_minutes,
            )
            if not np.allclose(
                rebuilt.to_numpy(dtype=float),
                frame["maintenance_risk"].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
            ):
                raise ValueError("Saved maintenance risk differs from shared calculation.")
            if sha256_file(path) != result["checkpoint_sha256"]:
                raise ValueError("Checkpoint mutated during evaluation.")
            previous = result
        combined = (
            pd.concat([frame for frame in cycle_frames if not frame.empty], ignore_index=True)
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        saved = pd.read_csv(
            store.workflow_dir(workflow_id) / "predictions.csv", parse_dates=["timestamp"]
        ).drop(columns="alarm")
        pd.testing.assert_frame_equal(
            combined, saved, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12
        )
        results[workflow_id] = {
            **verify_saved_evaluation(config, prepared, store, workflow_id),
            "initial_inference_max_absolute_difference": differences,
            "changed_weight_cycles": changes,
        }
    return results
