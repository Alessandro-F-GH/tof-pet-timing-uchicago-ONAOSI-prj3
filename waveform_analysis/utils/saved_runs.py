"""Shared run discovery, prediction replay and local waveform plots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from waveform_analysis.data.results import discover_runs, read_run
from waveform_analysis.data.view import mode_family, waveform_view
from waveform_analysis.engine.train import (
    saved_model_complete,
)
from waveform_analysis.signal.sample_mask import apply_sample_mask


LOCAL_GROUP_LABELS = {
    "good_positive": "Good positive correction",
    "good_negative": "Good negative correction",
    "bad_positive": "Bad positive correction",
    "bad_negative": "Bad negative correction",
    "typical": "Typical correction (median predicted output)",
}
LOCAL_PREDICTION_REPLAY_ATOL_PS = 0.1
LOCAL_PREDICTION_REPLAY_RTOL = 1e-3


def _validate_positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")



def normalize_windows(ml_window):
    """Normalize one or more selected ML windows."""
    if ml_window is None:
        return None
    values = [ml_window] if isinstance(ml_window, str) else list(ml_window)
    if not values:
        raise ValueError("At least one input window must be selected")
    normalized = tuple(dict.fromkeys(str(value).strip().lower() for value in values))
    if not all(normalized):
        raise ValueError("Window names cannot be empty")
    if "all" in normalized and len(normalized) != 1:
        raise ValueError("'all' cannot be combined with individual input windows")
    return normalized



def matches_window(config, ml_window):
    """Select an ML input window by its resolved run configuration name."""
    windows = normalize_windows(ml_window)
    return (
        windows is None
        or "all" in windows
        or str(config.get("window_name", "")).strip().lower() in windows
    )



def matches_mode(config, mode):
    """Select runs by the energy/timing family rather than internal mode names."""
    if mode is None:
        return True
    selected = str(mode).strip().lower()
    if selected not in {"energy", "timing"}:
        raise ValueError("mode must be 'energy' or 'timing'")
    return mode_family(config.get("mode")) == selected



def _resolve_model_run_directory(model_dir):
    """Resolve a run directory from its result folder or its local model/ child.

    The run directory owns the scientific metadata and its saved fitted model.
    """
    path = Path(model_dir).expanduser().resolve()
    for candidate in (path, path.parent):
        if (candidate / "metadata" / "manifest.json").is_file():
            return candidate
    raise ValueError(
        f"Cannot identify a saved-model run from {path}. Pass the run directory "
        "containing metadata/manifest.json, or its local model/ subdirectory; "
        "the selected path must refer to a complete run."
    )



def resolve_model_directory(spec, run_store, run_directory, *, explicit_model_dir=False):
    """Use the fitted model saved inside the selected result run."""
    model = run_store.model_dir
    if not saved_model_complete(spec, model):
        raise FileNotFoundError(f"Incomplete model directory: {model}")
    return model



def resolve_run_inputs(results=None, model_dir=None):
    """Load either all runs under a result root or one explicitly selected run."""
    if (results is None) == (model_dir is None):
        raise ValueError("Specify exactly one of results or model_dir")
    if model_dir is not None:
        directory = _resolve_model_run_directory(model_dir)
        return [read_run(directory)], directory
    root = Path(results).expanduser().resolve()
    runs = discover_runs(root)
    return runs, root



def apply_cache(config, *, cache_root=None, artifact_root=None):
    """Select a named cache bundle for prepared waveform inputs."""
    if artifact_root is not None:
        if cache_root is not None:
            raise ValueError("Choose one cache location")
        cache_root = Path(artifact_root).parent
    if cache_root is not None:
        root = Path(cache_root).expanduser().resolve()
        config["preprocessing"]["cache_dir"] = str(root / "preprocessing")
    return config



def effective_window(ml_window, *, model_dir):
    """Keep the historical Wide default for result-root scans.

    With one explicitly selected model run, its own window is authoritative
    unless the caller explicitly requests a filter.
    """
    if ml_window is None:
        return "all" if model_dir is not None else "wide"
    normalize_windows(ml_window)
    return ml_window



def _choose_indices(n, cap, seed):
    return np.sort(np.random.default_rng(seed).choice(n, size=min(n, cap), replace=False))



def _selection_seed(seed, role="blind_events"):
    """Stable, model-independent seed for a named TSHAP sampling role."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("TSHAP seed must be an integer")
    if role != "blind_events":
        raise ValueError(f"Unknown TSHAP sampling role: {role}")
    return int(seed)



def _check_prepared_grids(control, blind, mode):
    family = mode_family(mode)
    ctime = np.asarray(getattr(control, f"{family}_time_ps"))
    btime = np.asarray(getattr(blind, f"{family}_time_ps"))
    if not np.array_equal(ctime, btime):
        raise ValueError("Control and blind waveform grids differ")
    ct = getattr(control, f"{family}_transform")
    bt = getattr(blind, f"{family}_transform")
    if ct is None or bt is None:
        raise ValueError("Missing frozen waveform normalization")
    if any(not np.array_equal(getattr(ct, name), getattr(bt, name))
           for name in ("minimum", "maximum")):
        raise ValueError("Control and blind waveform normalization differs")
    return np.asarray(ctime, dtype=np.float64)



def _predict_array(spec, fitted, pair):
    # Match train._model_input exactly: feature transforms such as MultiRocket
    # may rely on contiguous [event, detector, sample] arrays after masking.
    values = np.ascontiguousarray(
        apply_sample_mask(np.asarray(pair, dtype=np.float32), fitted.sample_mask),
        dtype=np.float32,
    )
    if fitted.feature_transform is not None:
        # Never look up a cached feature row here: each occluded waveform is a
        # new signal and must pass through the fitted transform independently.
        values = fitted.feature_transform.apply(values)
    prediction = np.asarray(
        spec.predict(fitted.artifact, values), dtype=np.float64
    ).reshape(-1)
    if fitted.output_max_abs_ps is not None:
        prediction = np.clip(
            prediction, -fitted.output_max_abs_ps, fitted.output_max_abs_ps
        )
    return prediction



def _predict_bounded(spec, fitted, values, batch_size):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] != 2:
        raise ValueError("TSHAP expects [events, 2 detectors, samples]")
    chunk = batch_size
    if getattr(spec, "bounded_transform_batches", False) and fitted.feature_transform is not None:
        chunk = min(chunk, int(fitted.feature_transform.artifact.metadata["batch_size"]))
    output = np.empty(len(values), dtype=np.float64)
    for start in range(0, len(values), chunk):
        stop = min(start + chunk, len(values))
        prediction = _predict_array(spec, fitted, values[start:stop])
        if prediction.shape != (stop - start,) or not np.all(np.isfinite(prediction)):
            raise ValueError("TSHAP model returned invalid scalar predictions")
        output[start:stop] = prediction
    return output



def _load_materialized_local_predictions(run_store, blind, manifest, mode=None):
    """Load validated blind predictions from run-local artifacts."""
    predictions_path = Path(run_store.predictions_path)
    if not predictions_path.is_file():
        raise FileNotFoundError(
            f"Materialized blind predictions are missing: {predictions_path}"
        )

    with np.load(predictions_path, allow_pickle=False) as data:
        materialized = {key: np.asarray(data[key]) for key in data.files}

    required_arrays = {"event_id", "prediction_ps", "corrected_ps", "led_residual_ps"}
    missing_arrays = sorted(required_arrays - set(materialized))
    if missing_arrays:
        raise ValueError(
            "Materialized blind predictions are missing required arrays: "
            + ", ".join(missing_arrays)
        )

    metadata_fields = {"final_fit_fingerprint", "analysis_protocol_identity"}
    missing_metadata = metadata_fields - set(materialized)
    if missing_metadata:
        raise ValueError(f"Prediction file lacks metadata: {sorted(missing_metadata)}")

    event_ids = np.asarray(materialized["event_id"], dtype=np.int64)
    predictions = np.asarray(materialized["prediction_ps"], dtype=np.float64)
    corrected = np.asarray(materialized["corrected_ps"], dtype=np.float64)
    targets = np.asarray(materialized["led_residual_ps"], dtype=np.float64)
    expected_event_ids = np.asarray(blind.event_index, dtype=np.int64)
    expected_shape = (int(blind.n_events),)
    if any(values.shape != expected_shape for values in (
        event_ids, predictions, corrected, targets, expected_event_ids
    )):
        raise ValueError(
            "Materialized blind prediction arrays must contain exactly one value "
            "per prepared blind event"
        )
    if (
        np.unique(event_ids).size != event_ids.size
        or np.unique(expected_event_ids).size != expected_event_ids.size
    ):
        raise ValueError("Materialized and prepared blind event IDs must be unique")
    if set(event_ids.tolist()) != set(expected_event_ids.tolist()):
        raise ValueError(
            "Materialized blind prediction event IDs do not match the prepared blind population"
        )

    row_by_event_id = {
        int(event_id): row for row, event_id in enumerate(event_ids)
    }
    order = np.asarray(
        [row_by_event_id[int(event_id)] for event_id in expected_event_ids],
        dtype=np.int64,
    )
    predictions = predictions[order]
    corrected = corrected[order]
    targets = targets[order]

    expected_final_fit = str(
        manifest.get("stage_fingerprints", {}).get("final_fit") or ""
    )
    if not expected_final_fit:
        raise ValueError("Run manifest has no final-fit fingerprint for prediction validation")

    expected_protocol = str(
        blind.manifest.get("analysis_protocol_identity") or
        manifest.get("dataset_populations", {}).get("blind", {}).get(
            "analysis_protocol_identity"
        ) or ""
    )

    def metadata_text(name):
        value = np.asarray(materialized[name])
        if value.size != 1:
            raise ValueError(
                f"Materialized blind prediction metadata {name!r} must be scalar"
            )
        scalar = value.reshape(-1)[0]
        if isinstance(scalar, bytes):
            scalar = scalar.decode("utf-8")
        return str(scalar)

    if not expected_protocol:
        raise ValueError("Prepared blind dataset has no analysis-protocol identity")
    saved_final_fit = metadata_text("final_fit_fingerprint")
    saved_protocol = metadata_text("analysis_protocol_identity")
    if saved_final_fit != expected_final_fit:
        raise ValueError("Saved predictions do not match the final model")
    if saved_protocol != expected_protocol:
        raise ValueError("Saved predictions do not match the blind population")

    if not all(np.all(np.isfinite(values)) for values in (
        predictions, corrected, targets
    )):
        raise ValueError("Materialized blind predictions contain non-finite values")
    if not np.allclose(
        corrected, targets - predictions, rtol=1e-10, atol=1e-10
    ):
        raise ValueError(
            "Materialized corrected residuals are inconsistent with "
            "led_residual_ps - prediction_ps"
        )
    return predictions, targets



def _select_local_events(predictions, targets, events_per_group=2, extreme_margin=0.05):
    """Select two non-overlapping examples per correction/improvement category.

    Good examples target upper improvement quantiles; bad examples target lower
    improvement quantiles. The outer extreme_margin fraction is excluded, so
    examples are near the good/bad tails without selecting absolute extremes.
    Typical examples are closest to the median predicted correction.
    """
    _validate_positive_int("events_per_group", events_per_group)
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if predictions.ndim != 1 or targets.shape != predictions.shape or not predictions.size:
        raise ValueError("Local TSHAP selection requires matching nonempty prediction/target vectors")
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(targets)):
        raise ValueError("Local TSHAP selection requires finite predictions and targets")
    if not np.isfinite(extreme_margin) or not 0 < extreme_margin < 0.25:
        raise ValueError("extreme_margin must be greater than 0 and less than 0.25")

    improvement = np.abs(targets) - np.abs(targets - predictions)
    masks = {
        "good_positive": (predictions > 0) & (improvement > 0),
        "good_negative": (predictions < 0) & (improvement > 0),
        "bad_positive": (predictions > 0) & (improvement < 0),
        "bad_negative": (predictions < 0) & (improvement < 0),
    }
    selected = []
    used = set()
    for group in ("good_positive", "good_negative", "bad_positive", "bad_negative"):
        candidates = np.flatnonzero(masks[group])
        if candidates.size < events_per_group:
            raise ValueError(
                f"Cannot select {events_per_group} events for {group}: "
                f"only {candidates.size} eligible events"
            )
        values = improvement[candidates]
        order = candidates[np.argsort(values, kind="stable")]
        if group.startswith("good_"):
            quantiles = np.linspace(1.0 - 2.0 * extreme_margin, 1.0 - extreme_margin,
                                    events_per_group)
        else:
            quantiles = np.linspace(extreme_margin, 2.0 * extreme_margin, events_per_group)
        used_ranks = set()
        for quantile in quantiles:
            desired_rank = int(round(float(quantile) * (len(order) - 1)))
            available_ranks = [rank for rank in range(len(order)) if rank not in used_ranks]
            rank = min(available_ranks, key=lambda candidate: (abs(candidate - desired_rank), candidate))
            used_ranks.add(rank)
            index = int(order[rank])
            selected.append({"group": group, "index": index})
            used.add(index)

    median_prediction = float(np.median(predictions))
    typical_candidates = np.asarray([i for i in range(len(predictions)) if i not in used], dtype=np.int64)
    if typical_candidates.size < events_per_group:
        raise ValueError(
            f"Cannot select {events_per_group} non-overlapping typical events: "
            f"only {typical_candidates.size} events remain"
        )
    distance = np.abs(predictions[typical_candidates] - median_prediction)
    typical_order = typical_candidates[np.argsort(distance, kind="stable")]
    for index in typical_order[:events_per_group]:
        selected.append({"group": "typical", "index": int(index)})

    if len({item["index"] for item in selected}) != len(selected):
        raise AssertionError("Local TSHAP selection produced duplicate events")
    return selected, improvement, median_prediction



def _detector_difference(values):
    """Return the raw detector 1 minus detector 2 waveform."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ValueError("Expected an array with shape [2 detectors, samples]")
    return values[0] - values[1]



def _center_detector_difference(values, dataset_mean_difference):
    """Subtract the per-sample mean detector difference estimated across events."""
    difference = _detector_difference(values)
    dataset_mean = np.asarray(dataset_mean_difference, dtype=np.float64)
    if dataset_mean.shape != difference.shape:
        raise ValueError("Dataset mean difference must match the waveform sample grid")
    if not np.all(np.isfinite(dataset_mean)):
        raise ValueError("Dataset mean difference must be finite")
    return difference - dataset_mean



def _dataset_mean_difference_mv(
    dataset, mode, waveform_transform, seed, max_events=1000
):
    """Estimate mean detector difference per sample from a reproducible event sample."""
    _validate_positive_int("max_events", max_events)
    if dataset.n_events < 1:
        raise ValueError("Cannot estimate dataset mean from an empty population")
    indices = _choose_indices(
        dataset.n_events, max_events, _selection_seed(int(seed))
    )
    normalized = waveform_view(dataset, mode, indices).materialize()
    waveform_mv = np.asarray(waveform_transform.inverse(normalized), dtype=np.float64)
    if waveform_mv.ndim != 3 or waveform_mv.shape[1] != 2:
        raise ValueError("Dataset waveforms must have shape [events, 2 detectors, samples]")
    differences = waveform_mv[:, 0, :] - waveform_mv[:, 1, :]
    if not np.all(np.isfinite(differences)):
        raise ValueError("Dataset sample used for mean difference contains non-finite values")
    return np.mean(differences, axis=0), indices



def _native_led_baselines(
    dataset, mode, dataset_indices, baseline_window_ns
):
    """Read trigger-relative baselines from the prepared population native cache."""

    dataset_indices = np.asarray(dataset_indices, dtype=np.int64).reshape(-1)
    if dataset_indices.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if np.any(dataset_indices < 0) or np.any(dataset_indices >= dataset.n_events):
        raise ValueError("LED baseline dataset indices are out of range")
    relative_path = dataset.manifest.get("native_cache_relative_path")
    if not relative_path:
        raise ValueError("Prepared waveform manifest lacks native_cache_relative_path")
    dataset_root = next(
        (parent.parent for parent in dataset.directory.parents
         if parent.name == "datasets"),
        None,
    )
    if dataset_root is None:
        raise ValueError("Prepared dataset is not inside its named cache tree")
    native_path = (dataset_root / relative_path).resolve()
    if not native_path.is_relative_to(dataset_root.resolve()):
        raise ValueError("Native cache path escapes the selected cache root")
    native_manifest = json.loads((native_path / "manifest.json").read_text(encoding="utf-8"))
    family = mode_family(mode)
    if (
        native_manifest.get("source") != dataset.manifest.get("analysis_source")
        or native_manifest.get("mode") != mode
        or native_manifest.get("family") != family
    ):
        raise ValueError("Native waveform artifact does not match prepared dataset provenance")
    source_event_ids = np.asarray(dataset.event_index, dtype=np.int64)[dataset_indices]
    native_event_ids = np.asarray(
        np.load(native_path / "event_index.npy", mmap_mode="r"), dtype=np.int64
    )
    row_lookup = {int(event_id): row for row, event_id in enumerate(native_event_ids)}
    missing = [int(event_id) for event_id in source_event_ids if int(event_id) not in row_lookup]
    if missing:
        raise ValueError(f"Native waveform artifact is missing prepared events: {missing[:5]}")
    rows = np.asarray([row_lookup[int(event_id)] for event_id in source_event_ids], dtype=np.int64)
    waves = np.load(native_path / f"{family}_windows_mV.npy", mmap_mode="r")
    intervals = np.load(native_path / f"{family}_sample_interval_s.npy", mmap_mode="r")
    from waveform_analysis.signal.baseline import baseline_level_mV
    baseline = np.empty((len(rows), 2), dtype=np.float64)
    for output_row, native_row in enumerate(rows):
        for detector in range(2):
            baseline[output_row, detector] = baseline_level_mV(
                waves[native_row, detector],
                float(intervals[native_row, detector]),
                float(native_manifest["materialized_window_ns"]["before"]),
                baseline_window_ns,
            )
    if not np.all(np.isfinite(baseline)):
        raise ValueError("Native LED baselines contain non-finite values")
    return baseline



def _led_reference_levels(baseline_mv, threshold_mv):
    """Convert the calibrated baseline-relative LED threshold to absolute mV."""
    baseline = np.asarray(baseline_mv, dtype=np.float64).reshape(-1)
    if baseline.shape != (2,) or not np.all(np.isfinite(baseline)):
        raise ValueError("Expected two finite detector baseline levels")
    if not np.isfinite(threshold_mv):
        raise ValueError("LED threshold must be finite")
    return baseline + float(threshold_mv)



def _led_line_extent(time_ns):
    """Limit the LED reference line to the waveform start and time zero."""
    time_ns = np.asarray(time_ns, dtype=np.float64).reshape(-1)
    if time_ns.size == 0 or not np.all(np.isfinite(time_ns)):
        raise ValueError("LED line time grid must contain finite samples")
    start = float(time_ns[0])
    end = float(time_ns[-1])
    return (start, 0.0) if start <= 0.0 <= end else (start, end)



def _plot_local_event(path, *, time_ps, waveform_mv, dataset_mean_difference_mv,
                      led_baseline_mv, attribution, group, event_id, target_ps,
                      prediction_ps, improvement_ps, led_threshold_mv,
                      window_starts=None, window_scores=None, window_samples=None,
                      attribution_method="TSHAP",
                      positive_window_scores=None, negative_window_scores=None,
                      separate_detector_importance=False,
                      highlight_time_ranges_ns=None):
    """Plot the shared detector-waveform and temporal-attribution local layout.

    TSHAP uses one paired score; linear SHAP may supply separate detector scores.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_ns = np.asarray(time_ps, dtype=np.float64) / 1000.0
    waveform_mv = np.asarray(waveform_mv, dtype=np.float64)
    attribution = np.asarray(attribution, dtype=np.float64)
    if waveform_mv.shape != (2, time_ns.size) or attribution.shape != waveform_mv.shape:
        raise ValueError("Local TSHAP plot arrays must have shape [2 detectors, samples]")
    if not np.all(np.isfinite(waveform_mv)) or (
        led_baseline_mv is not None and not np.isfinite(led_threshold_mv)
    ):
        raise ValueError("Waveforms and supplied LED threshold must be finite")

    if not separate_detector_importance:
        waveform_difference = _center_detector_difference(waveform_mv, dataset_mean_difference_mv)
    if led_baseline_mv is None:
        led_levels_mv = None
    else:
        led_levels_mv = _led_reference_levels(led_baseline_mv, led_threshold_mv)
        led_line_start_ns, led_line_end_ns = _led_line_extent(time_ns)

    if positive_window_scores is not None:
        fig, axes = plt.subplots(
            3, 1, figsize=(12.5, 8.5),
            sharex=True, constrained_layout=True,
        )
    else:
        fig, axes = plt.subplots(
            3, 1, figsize=(12.5, 8.5), sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": [1.0, 0.85, 1.1]},
        )
    label = LOCAL_GROUP_LABELS[group]
    fig.suptitle(
        f"{label} | event {int(event_id)}\n"
        f"Predicted correction: {prediction_ps:+.2f} ps | "
        f"Signed improvement: {improvement_ps:+.2f} ps | "
        f"Target correction: {target_ps:+.2f} ps | "
        f"Final residual: {target_ps - prediction_ps:+.2f} ps",
        fontsize=11,
    )

    ax = axes[0]
    ax.plot(time_ns, waveform_mv[0], linewidth=1.15, label="Detector 1")
    ax.plot(time_ns, waveform_mv[1], linewidth=1.15, label="Detector 2")
    if led_levels_mv is not None:
        ax.hlines(led_levels_mv[0], xmin=led_line_start_ns, xmax=led_line_end_ns,
                  linestyle="--", linewidth=0.9,
                  label=f"Detector 1 LED threshold ({led_levels_mv[0]:.1f} mV)")
        ax.hlines(led_levels_mv[1], xmin=led_line_start_ns, xmax=led_line_end_ns,
                  linestyle=":", linewidth=0.9,
                  label=f"Detector 2 LED threshold ({led_levels_mv[1]:.1f} mV)")
    ax.set_title("Detector waveforms")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="best", fontsize=9, ncols=3)

    if not separate_detector_importance:
        ax = axes[1]
        ax.plot(time_ns, waveform_difference, linewidth=1.15,
                label="Detector difference − dataset mean")
        ax.axhline(0.0, color="0.4", linestyle=":", linewidth=0.8)
        ax.set_title("Detector difference relative to dataset mean")
        ax.set_ylabel("Amplitude difference (mV)")
        ax.grid(True, alpha=0.22, linewidth=0.6)
        ax.legend(loc="best", fontsize=9)
    if positive_window_scores is not None:
        if window_starts is None or window_samples is None or negative_window_scores is None:
            raise ValueError("Signed grouped SHAP needs starts, width, and both signs")
        starts = np.asarray(window_starts, dtype=np.int64)
        positive = np.asarray(positive_window_scores, dtype=np.float64)
        negative = np.asarray(negative_window_scores, dtype=np.float64)
        n_channels = 2 if separate_detector_importance else 1
        if positive.shape != (n_channels, len(starts)) or negative.shape != positive.shape:
            raise ValueError("Signed SHAP scores have wrong shape")
        dt = float(np.median(np.diff(time_ps)))
        group_widths = np.minimum(int(window_samples), len(time_ps) - starts)
        centers = (time_ps[starts] + 0.5 * (group_widths - 1) * dt) / 1000.0
        widths_ns = group_widths * dt / 1000.0
        for detector in range(n_channels):
            ax = axes[detector + 1] if separate_detector_importance else axes[2]
            ax.bar(centers, positive[detector], width=0.9 * widths_ns,
                   color="#4c78a8", label="Positive SHAP")
            ax.bar(centers, negative[detector], width=0.9 * widths_ns,
                   color="#e45756", label="Negative SHAP")
            ax.axhline(0, color="0.4", linewidth=0.7)
            ax.set_title(
                f"Detector {detector + 1} Linear SHAP" if separate_detector_importance
                else "Pair Linear SHAP"
            )
            ax.set_ylabel("Contribution (ps)")
            ax.grid(True, alpha=0.22, linewidth=0.6)
            ax.legend(loc="best", fontsize=9)
        axes[-1].set_xlabel("Waveform time (ns)")
    else:
        ax = axes[2]
        if window_starts is None or window_scores is None or window_samples is None:
            raise ValueError("Local signed histogram requires raw pair-level window scores")
        scores = np.asarray(window_scores, dtype=np.float64)
        starts = np.asarray(window_starts, dtype=np.int64)
        if scores.ndim != 2 or scores.shape[1] != len(starts) or scores.shape[0] not in (1, 2):
            raise ValueError("Local window scores must have shape [1 or 2, windows]")
        dt = float(np.median(np.diff(time_ps)))
        centers = (time_ps[starts] + window_samples * dt / 2) / 1000
        width = window_samples * dt / 1000
        if scores.shape[0] == 1:
            ax.bar(centers, scores[0], width=width, color="#4c78a8",
                   edgecolor="#4c78a8", linewidth=0.5, label="Paired detectors")
        else:
            for detector in range(2):
                ax.bar(centers + (detector - 0.5) * 0.44 * width,
                       scores[detector], width=0.44 * width,
                       label=f"Detector {detector + 1}")
        ax.axhline(0, color="0.4", linewidth=0.7)
        ax.set_title(f"Signed {attribution_method} window contributions")
        ax.set_ylabel("Pair contribution (ps)")
        ax.set_xlabel("Waveform time (ns)")
        ax.grid(True, alpha=0.22, linewidth=0.6)
        ax.legend(loc="best", fontsize=9)
    # Visual reference only: preserve the signal and attribution data unchanged.
    # The middle difference panel is deliberately excluded from the shading.
    if highlight_time_ranges_ns:
        importance_axes = axes[1:] if separate_detector_importance else axes[-1:]
        for shaded_ax in (axes[0], *importance_axes):
            for start_ns, end_ns in highlight_time_ranges_ns:
                shaded_ax.axvspan(
                    float(start_ns), float(end_ns), color="0.75",
                    alpha=0.25, linewidth=0, zorder=0,
                )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)



