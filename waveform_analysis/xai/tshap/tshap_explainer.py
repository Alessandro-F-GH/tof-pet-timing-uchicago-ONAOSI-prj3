"""Post-training TSHAP for frozen TOF-PET waveform regressors.

Uses the upstream tshap library for window interpolation and ROI extraction.
Only its perturbation scorer is overridden to avoid the upstream all-at-once
allocation and repeated array stacking on long waveforms.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from waveform_analysis.reporting.attribution_plots import plot_metadata
import shutil
import tempfile
from importlib.metadata import version

import numpy as np

from waveform_analysis.core.io import atomic_json, canonical_hash
from waveform_analysis.data.results import batch_root, resolve_run_config
from waveform_analysis.data.view import mode_family, waveform_view
from waveform_analysis.engine.train import (
    load_fitted_model, predict_indices, release_training_memory, saved_model_complete,
)
from waveform_analysis.data.prepared_cache import PreparedCacheLookup
from waveform_analysis.data.storage import RunStore
from waveform_analysis.engine.diagnostics import diagnostic_random_state
from waveform_analysis.models import get_model
from waveform_analysis.utils.saved_runs import (
    LOCAL_GROUP_LABELS, LOCAL_PREDICTION_REPLAY_ATOL_PS, LOCAL_PREDICTION_REPLAY_RTOL,
    _validate_positive_int as _validate_positive_int,
    normalize_windows as normalize_windows,
    matches_window as matches_window,
    matches_mode as matches_mode,
    _resolve_model_run_directory as _resolve_model_run_directory,
    resolve_model_directory as resolve_model_directory,
    resolve_run_inputs as resolve_run_inputs,
    apply_cache as apply_cache,
    effective_window as effective_window,
    _choose_indices as _choose_indices,
    _selection_seed as _selection_seed,
    _check_prepared_grids as _check_prepared_grids,
    _predict_array as _predict_array,
    _predict_bounded as _predict_bounded,
    _load_materialized_local_predictions as _load_materialized_local_predictions,
    _select_local_events as _select_local_events,
    _detector_difference as _detector_difference,
    _center_detector_difference as _center_detector_difference,
    _dataset_mean_difference_mv as _dataset_mean_difference_mv,
    _native_led_baselines as _native_led_baselines,
    _led_reference_levels as _led_reference_levels,
    _led_line_extent as _led_line_extent,
    _plot_local_event as _plot_local_event,
)

TSHAP_METHOD_VERSION = 11
GLOBAL_PLOT_VERSION = 21
REQUIRED_ARTIFACTS = (
    "summary.json", "attributions.npz", "global_importance.csv",
    "signed_window_importance.csv", "global_importance.png",
)


def _sample_control_baselines(control, mode, *, n_baselines, seed):
    """Choose fixed, paired waveform references from control (never blind).

    Their identity is deterministic and is shared by both Shapley coalitions.
    """
    if n_baselines < 1 or control.n_events < 1:
        raise ValueError("At least one control baseline is required")
    indices = np.sort(np.random.default_rng(int(seed) + 17).choice(
        control.n_events, size=min(n_baselines, control.n_events), replace=False
    ))
    waves = np.ascontiguousarray(
        waveform_view(control, mode, indices).materialize(), dtype=np.float32
    )
    if waves.ndim != 3 or waves.shape[1] != 2 or not np.all(np.isfinite(waves)):
        raise ValueError("Control TSHAP baselines must have shape [events, 2, time]")
    return waves, np.asarray(control.event_index[indices], dtype=np.int64)


def _two_feature_shapley(full, empty, keep_only, remove_window):
    """Exact 2-player Shapley value of temporal window W, not occlusion."""
    return 0.5 * ((keep_only - empty) + (full - remove_window))


def _new_explainer(window_samples, stride_samples, roi, predict_batch_size,
                   sample_mask=None):
    """Bounded, paired-window adaptation of the original background TSHAP."""
    try:
        from tshap.tshap import TSHAPExplainer
    except ImportError as exc:
        raise ImportError("TSHAP requires: pip install tshap==0.0.1") from exc

    class BoundedTSHAP(TSHAPExplainer):
        """Upstream temporal aggregation with paired two-player Shapley scores."""

        def __init__(self, *args, sample_mask=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.sample_mask = (
                None if sample_mask is None
                else np.asarray(sample_mask, dtype=bool).reshape(-1).copy()
            )

        def _explain_instance(self, fnc, input_sample, baselines):
            """Occlude each retained temporal window in both detector signals together."""
            n_channels, series_length = input_sample.shape
            if n_channels != 2:
                raise ValueError("Paired TSHAP requires exactly two detector signals")
            self._last_series_length = series_length
            valid_starts, valid_at_start, _ = _valid_window_starts(
                series_length, self.window_length, self.stride, self.sample_mask
            )
            if not valid_starts:
                raise ValueError(
                    "The model sample mask leaves no valid TSHAP windows at this window size"
                )
            positions = [(-1, start) for start in valid_starts]
            scores = self._calculate_window_attrib_scores(
                fnc, input_sample, baselines, positions
            )
            reshaped = np.zeros(input_sample.shape, dtype=np.float64)
            for channel in range(n_channels):
                for j, (start, score) in enumerate(zip(valid_starts, scores)):
                    reshaped[channel, start] = score
                    if j + 1 >= len(valid_starts):
                        continue
                    next_start = valid_starts[j + 1]
                    if (
                        next_start - start == self.stride
                        and np.all(valid_at_start[start:next_start + 1])
                    ):
                        reshaped[channel, start:next_start + 1] = np.linspace(
                            score, scores[j + 1], next_start - start + 1
                        )

            window_exp = np.zeros(input_sample.shape, dtype=np.float64)
            for channel in range(n_channels):
                for start in range(series_length):
                    if not valid_at_start[start] or reshaped[channel, start] == 0:
                        continue
                    stop = min(start + self.window_length, series_length)
                    window_exp[channel, start:stop] += (
                        reshaped[channel, start]
                        / (self.window_length * min(start + 1, self.stride))
                    )
            return window_exp, reshaped

        def _find_rois_v2(self, window_scores):
            rois = super()._find_rois_v2(window_scores)
            n_samples = getattr(
                self, "_last_series_length",
                self.sample_mask.size if self.sample_mask is not None else len(window_scores),
            )
            candidates = _candidate_window_starts(
                n_samples, self.window_length, self.stride
            )
            allowed_starts = set(candidates[1:-1] if len(candidates) > 2 else [])
            keep = (
                np.ones(n_samples, dtype=bool) if self.sample_mask is None
                else self.sample_mask
            )
            retained = []
            for roi in rois:
                start, width = int(roi[1]), int(roi[2])
                stop = min(start + width, keep.size)
                if (
                    start in allowed_starts
                    and 0 <= start < stop
                    and np.all(keep[start:stop])
                ):
                    retained.append(roi)
            return retained

        def _calculate_window_attrib_scores(self, fnc, input_sample, baselines, window_positions):
            """Exact two-feature Shapley averaged over reference waveforms.

            For each b, the SAME b is used for both complement coalitions:
            phi = (f(x)-f(x_outside,b_inside)
                   +f(x_inside,b_outside)-f(b))/2.
            All predicted waveforms are bounded in memory.
            """
            sample = np.asarray(input_sample, np.float32)
            reference = np.asarray(baselines, np.float32)
            if sample.ndim != 2 or sample.shape[0] != 2:
                raise ValueError("TSHAP requires one two-detector input")
            if (reference.ndim != 3 or reference.shape[1:] != sample.shape
                    or len(reference) < 1 or not np.all(np.isfinite(reference))):
                raise ValueError("Invalid paired TSHAP control baselines")
            full = np.asarray(fnc(sample[None]), np.float64)
            if full.shape != (1,) or not np.isfinite(full).all():
                raise ValueError("Invalid full-waveform prediction")
            # Cache baseline predictions for the current explainer/model.
            # This same reference cohort is used across blind events and ROIs.
            signature = (id(baselines), reference.shape)
            if getattr(self, "_reference_signature", None) != signature:
                reference_predictions = []
                for start in range(0, len(reference), predict_batch_size):
                    pred = np.asarray(fnc(reference[start:start+predict_batch_size]),
                                      np.float64)
                    if pred.shape != (min(predict_batch_size, len(reference)-start),):
                        raise ValueError("Invalid TSHAP reference predictions")
                    reference_predictions.append(pred)
                self._reference_predictions = np.concatenate(reference_predictions)
                self._reference_signature = signature

            scores = np.empty(len(window_positions), dtype=np.float64)
            per_chunk = max(1, predict_batch_size // 2)
            for i, position in enumerate(window_positions):
                channel, start = int(position[0]), int(position[1])
                width = int(position[2]) if len(position) == 3 else self.window_length
                stop = min(start + width, sample.shape[-1])
                if channel != -1 or start < 0 or stop <= start:
                    raise ValueError("Invalid paired temporal TSHAP window")
                value = 0.0
                for first in range(0, len(reference), per_chunk):
                    last = min(first + per_chunk, len(reference))
                    current = reference[first:last]
                    removed = np.broadcast_to(sample[None], current.shape).copy()
                    removed[:, :, start:stop] = current[:, :, start:stop]
                    retained = current.copy()
                    retained[:, :, start:stop] = sample[None, :, start:stop]
                    coalition_batch = np.empty(
                        (2*len(current), *sample.shape), dtype=np.float32)
                    coalition_batch[0::2] = removed
                    coalition_batch[1::2] = retained
                    predicted = np.asarray(fnc(coalition_batch), np.float64)
                    if predicted.shape != (2*len(current),):
                        raise ValueError("Invalid paired coalition predictions")
                    value += np.sum(_two_feature_shapley(
                        full[0], self._reference_predictions[first:last],
                        predicted[1::2], predicted[0::2]))
                scores[i] = value / len(reference)
            self.last_window_positions = [(-1, int(p[1])) for p in window_positions]
            self.last_window_scores = scores.copy()
            return scores

    return BoundedTSHAP(
        window_length=window_samples,
        stride=stride_samples,
        interpolation=True,
        roi=roi,
        sample_mask=sample_mask,
    )
def _candidate_window_starts(series_length, window_samples, stride_samples):
    """Match upstream TSHAP's candidate-window grid, including its final partial window."""
    return list(range(
        0,
        min(series_length, series_length - window_samples + stride_samples),
        stride_samples,
    ))

def _valid_window_starts(series_length, window_samples, stride_samples, sample_mask=None):
    """Keep interior candidate windows wholly inside the model's retained samples."""
    if sample_mask is None:
        keep = np.ones(series_length, dtype=bool)
    else:
        keep = np.asarray(sample_mask, dtype=bool).reshape(-1)
        if keep.size != series_length:
            raise ValueError(
                f"TSHAP sample mask has {keep.size} entries but waveform has {series_length} samples"
            )
    valid_at_start = np.asarray([
        bool(np.all(keep[start:min(start + window_samples, series_length)]))
        for start in range(series_length)
    ], dtype=bool)
    candidates = _candidate_window_starts(series_length, window_samples, stride_samples)
    # Boundary windows can be dominated by padding, incomplete context, or
    # edge-specific imputation artifacts. Exclude them before applying the mask.
    interior_candidates = candidates[1:-1] if len(candidates) > 2 else []
    return [start for start in interior_candidates if valid_at_start[start]], valid_at_start, keep

def _sample_mask_window_summary(sample_mask, series_length, window_samples, stride_samples, retained_starts):
    candidates = _candidate_window_starts(series_length, window_samples, stride_samples)
    keep = (
        np.ones(series_length, dtype=bool) if sample_mask is None
        else np.asarray(sample_mask, dtype=bool).reshape(-1)
    )
    retained = set(int(start) for start in np.asarray(retained_starts).reshape(-1))
    interior = candidates[1:-1] if len(candidates) > 2 else []
    boundary_excluded = len(candidates) - len(interior)
    mask_excluded = len(set(interior) - retained)
    return {
        "mask_applied": sample_mask is not None,
        "input_samples": int(series_length),
        "retained_samples": int(np.count_nonzero(keep)),
        "masked_samples": int(keep.size - np.count_nonzero(keep)),
        "candidate_windows": int(len(candidates)),
        "retained_windows": int(len(retained)),
        "excluded_windows": int(len(candidates) - len(retained)),
        "excluded_boundary_windows": int(boundary_excluded),
        "excluded_mask_windows": int(mask_excluded),
        "rule": "exclude the first and last candidate windows; among interior windows, retain only those whose covered samples are all retained by the frozen model sample mask; do not interpolate across masked gaps",
    }

def _raw_window_data(explainer):
    """Return one pair-level signed score for each temporal window."""
    positions = getattr(explainer, "last_window_positions", None)
    scores = getattr(explainer, "last_window_scores", None)
    if positions is None or scores is None:
        raise ValueError("Missing raw paired TSHAP window scores")
    starts = np.asarray(
        [start for channel, start in positions if channel == -1], dtype=np.int64
    )
    values = np.asarray(scores, dtype=np.float64).reshape(1, -1)
    if starts.size == 0 or values.shape[1] != starts.size:
        raise ValueError("Inconsistent paired TSHAP windows")
    return starts, values
def _signed_means(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return np.maximum(scores, 0).mean(axis=0), np.minimum(scores, 0).mean(axis=0)

def _signed_histogram(ax, time_ps, starts, window_samples, positive, negative, *, label=True):
    dt = float(np.median(np.diff(time_ps)))
    centers = (time_ps[starts] + window_samples * dt / 2) / 1000
    # Each sign bar spans the complete temporal window. Since positive and
    # negative values extend on opposite sides of zero, they can share a center.
    width = window_samples * dt / 1000
    ax.bar(centers, positive, width=width, color="#2585bd",
           label="Positive" if label else None)
    ax.bar(centers, negative, width=width, color="#de8546",
           label="Negative" if label else None)
    ax.axhline(0, color="0.4", linewidth=0.7)
    if label:
        ax.legend(loc="best", fontsize=8)

def _write_signed_csv(destination, time_ps, starts, positive, negative, window_samples):
    """Write one signed pair-level contribution for every temporal window."""
    dt = float(np.median(np.diff(np.asarray(time_ps, dtype=np.float64))))
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    expected = (1, len(starts))
    if positive.shape != expected or negative.shape != expected:
        raise ValueError("Paired signed contributions must have one score per window")
    with (Path(destination) / "signed_window_importance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "importance_source", "window_start_ps", "window_end_ps",
            "mean_positive_contribution_ps", "mean_negative_contribution_ps",
        ))
        for j, start in enumerate(starts):
            writer.writerow((
                "pair",
                float(time_ps[start]),
                float(time_ps[start] + window_samples * dt),
                float(positive[0, j]),
                float(negative[0, j]),
            ))
def _format_global_model_name(model_name):
    """Return publication-friendly model labels while preserving common acronyms."""
    known = {
        "direct_linear_ridge": "Direct Linear Ridge",
        "shared_linear_ridge": "Shared Linear Ridge",
        "direct_minirocket": "Direct MiniRocket",
        "shared_minirocket": "Shared MiniRocket",
        "direct_rdst": "Direct RDST",
        "shared_rdst": "Shared RDST",
        "direct_hydra": "Direct Hydra",
        "shared_hydra": "Shared Hydra",
        "direct_multirocket": "Direct MultiRocket",
        "shared_multirocket": "Shared MultiRocket",
        "direct_multirocket_rdst": "Direct MultiRocket + RDST",
        "shared_multirocket_rdst": "Shared MultiRocket + RDST",
        "direct_mlp": "Direct MLP",
        "antisymmetric_mlp": "Antisymmetric MLP",
        "independent_cnn1d": "Independent CNN",
        "shared_cnn1d": "Shared CNN",
        "onishi_cnn": "Onishi CNN",
        "locally_connected_mlp": "Locally Connected MLP",
    }
    return known.get(str(model_name).lower(), str(model_name).replace("_", " ").title())


def _find_board_label(*paths):
    """Find a known detector-board label from result or XAI paths."""
    for path in paths:
        if path is None:
            continue
        for part in reversed(Path(path).expanduser().parts):
            if part.upper() in {"UC", "FBK"}:
                return part.upper()
    return "Unknown board"


def _global_plot_context(destination, summary):
    """Recover model and dataset labels from saved metadata."""
    identity = summary.get("identity", {})
    model_name = str(identity.get("model") or summary.get("model_name") or destination.parent.name)
    mode = str(identity.get("mode") or summary.get("mode") or "")
    window_name = str(summary.get("window_name") or destination.parent.parent.name)
    board_name = str(summary.get("board") or _find_board_label(destination))
    settings = summary.get("settings", {})
    window_samples = int(
        summary.get("tshap_window_samples", settings.get("window_samples", 1))
    )
    if window_samples < 1:
        window_samples = 1
    return {
        "model_name": model_name,
        "mode": mode,
        "window_name": window_name,
        "board_name": board_name,
        "n_events": int(summary.get("n_explained_events", 0)),
        "window_samples": window_samples,
    }
def _write_global_importance_csv(destination, time_ps, pair_importance, roi_importance=None):
    """Write a single pair-level absolute-importance curve."""
    time_ps = np.asarray(time_ps, dtype=np.float64)
    pair_importance = np.asarray(pair_importance, dtype=np.float64)
    if pair_importance.shape != time_ps.shape:
        raise ValueError("Pair importance must have one value per waveform sample")
    if not np.all(np.isfinite(pair_importance)) or np.any(pair_importance < 0):
        raise ValueError("Pair importance must be finite and non-negative")
    if roi_importance is not None:
        roi_importance = np.asarray(roi_importance, dtype=np.float64)
        if roi_importance.shape != time_ps.shape:
            raise ValueError("Pair ROI importance must have one value per waveform sample")
    with (Path(destination) / "global_importance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "importance_source",
            "time_ps",
            "mean_absolute_tshap_importance_ps_per_sample",
            "roi_mean_absolute_tshap_importance_ps",
        ))
        for index, time_value in enumerate(time_ps):
            writer.writerow((
                "pair",
                float(time_value),
                float(pair_importance[index]),
                float(roi_importance[index]) if roi_importance is not None else "",
            ))
def _add_saliency_line(ax, time_ns, waveform_mv, importance, *, norm, cmap, linestyle):
    """Draw a physical waveform whose segment colours encode absolute importance."""
    from matplotlib.collections import LineCollection

    points = np.column_stack((time_ns, waveform_mv))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    segment_importance = 0.5 * (importance[:-1] + importance[1:])
    line = LineCollection(
        segments,
        cmap=cmap,
        norm=norm,
        linewidths=3.5,
        linestyles=linestyle,
        zorder=3,
        capstyle="round",
        joinstyle="round",
    )
    line.set_array(segment_importance)
    ax.add_collection(line)
    return line


def _plot_global(
    destination, time_ps, pair_importance, mean_waveform_mv, *,
    model_name, mode, window_name, board_name, n_events,
    window_samples, window_starts, signed_positive, signed_negative,
    std_waveform_mv=None,
):
    from waveform_analysis.reporting.attribution_plots import plot_global_attributions
    if std_waveform_mv is not None:
        sd = np.asarray(std_waveform_mv)
        if sd.shape != np.shape(mean_waveform_mv) or not np.isfinite(sd).all() or np.any(sd < 0):
            raise ValueError("Invalid waveform standard deviations")
    plot_global_attributions(
        destination, time_ps=time_ps, mean_waveform_mv=mean_waveform_mv,
        window_starts=window_starts, window_samples=window_samples,
        mean_positive_ps=signed_positive, mean_negative_ps=signed_negative,
        method_name="TSHAP", model_name=model_name, window_name=window_name, mode=mode,
    )

def _publish_directory(temporary, destination, overwrite):
    """Publish atomically on the same filesystem; restore an old result on failure."""
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Incomplete TSHAP result exists: {destination}; use --overwrite")
    old = None
    if destination.exists():
        old = destination.parent / (".old-" + next(tempfile._get_candidate_names()))
        os.replace(destination, old)
    try:
        os.replace(temporary, destination)
    except BaseException:
        if old is not None:
            os.replace(old, destination)
        raise
    else:
        if old is not None:
            shutil.rmtree(old)


def _complete(destination, fingerprint):
    if not all((destination / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    try:
        return json.loads((destination / "summary.json").read_text(encoding="utf-8")).get("identity_sha256") == fingerprint
    except (ValueError, OSError):
        return False


LOCAL_PLOT_VERSION = 14


def _refresh_local_presentation(
    destination, *, waveform_transform, led_threshold_mv, baseline_window_ns,
    dataset, mode, seed, window_name=None
):
    """Refresh plots from cached attributions and a cached dataset-mean waveform."""
    summary_path = destination / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(destination / "local_attributions.npz") as saved:
        arrays = {key: np.asarray(saved[key]) for key in saved.files}
    if (
        summary.get("plot_version", 0) >= LOCAL_PLOT_VERSION
        and "dataset_mean_difference_mv" in arrays
        and "led_baseline_mv" in arrays
    ):
        return

    time_ps = np.asarray(arrays["time_ps"], dtype=np.float64)
    waves = np.asarray(arrays["waveform_normalized"], dtype=np.float64)
    attributions = np.asarray(arrays["attribution_ps_per_sample"], dtype=np.float64)
    event_ids = np.asarray(arrays["event_id"], dtype=np.int64)
    groups = np.asarray(arrays["group"]).astype(str)
    targets = np.asarray(arrays["target_correction_ps"], dtype=np.float64)
    predictions = np.asarray(arrays["predicted_correction_ps"], dtype=np.float64)
    improvements = np.asarray(arrays["signed_improvement_ps"], dtype=np.float64)

    waveform_mv = np.asarray(
        arrays["waveform_mv"] if "waveform_mv" in arrays
        else waveform_transform.inverse(waves),
        dtype=np.float64,
    )
    selected_led_times_ps = np.asarray(arrays["led_time_ps"], dtype=np.float64)
    if selected_led_times_ps.shape != (len(event_ids), 2):
        raise ValueError("Cached local LED crossing times must have shape [events, 2]")
    threshold = float(np.asarray(
        arrays["led_threshold_mv"] if "led_threshold_mv" in arrays
        else led_threshold_mv
    ).reshape(()))
    if "dataset_index" not in arrays:
        raise ValueError("Cached local explanations are missing dataset indices")
    led_baselines_mv = _native_led_baselines(
        dataset, mode, arrays["dataset_index"], baseline_window_ns
    )

    if "dataset_mean_difference_mv" in arrays:
        dataset_mean = np.asarray(arrays["dataset_mean_difference_mv"], dtype=np.float64)
        mean_indices = np.asarray(
            arrays.get("dataset_mean_sample_indices", np.empty(0, dtype=np.int64)),
            dtype=np.int64,
        )
    else:
        dataset_mean, mean_indices = _dataset_mean_difference_mv(
            dataset, mode, waveform_transform, seed, max_events=1000
        )
    if dataset_mean.shape != time_ps.shape or not np.all(np.isfinite(dataset_mean)):
        raise ValueError("Cached dataset mean difference does not match the waveform grid")

    arrays["waveform_mv"] = waveform_mv
    arrays["led_time_ps"] = selected_led_times_ps
    arrays["led_baseline_mv"] = led_baselines_mv
    arrays["led_threshold_mv"] = np.asarray(threshold, dtype=np.float64)
    arrays["dataset_mean_difference_mv"] = dataset_mean
    arrays["dataset_mean_sample_indices"] = mean_indices

    plot_names = []
    for i in range(len(event_ids)):
        plot_name = f"{groups[i]}__event_{int(event_ids[i])}.png"
        _plot_local_event(
            destination / plot_name,
            time_ps=time_ps,
            waveform_mv=waveform_mv[i],
            dataset_mean_difference_mv=dataset_mean,
            led_baseline_mv=led_baselines_mv[i],
            attribution=attributions[i],
            window_starts=np.asarray(arrays["window_starts"], dtype=np.int64),
            window_scores=np.asarray(arrays["raw_window_scores_ps"], dtype=np.float64)[i],
            window_samples=int(arrays["window_samples"]),
            group=groups[i],
            event_id=int(event_ids[i]),
            target_ps=float(targets[i]),
            prediction_ps=float(predictions[i]),
            improvement_ps=float(improvements[i]),
            led_threshold_mv=threshold,
            highlight_time_ranges_ns=((-1.5, 2.0),) if str(window_name).lower() == "wide" else None,
        )
        plot_names.append(plot_name)

    refreshed = destination / "local_attributions.refresh.npz"
    np.savez_compressed(refreshed, **arrays)
    os.replace(refreshed, destination / "local_attributions.npz")
    summary["plots"] = plot_names
    summary["plot_version"] = LOCAL_PLOT_VERSION
    summary["signal_units"] = "mV (inverse of frozen prepared waveform normalization)"
    summary["led_threshold_mV"] = threshold
    summary["led_baseline_source"] = "original blind-native waveform using the timing pipeline baseline window"
    summary["led_reference_line_extent"] = "waveform start to time zero"
    summary["difference_centering"] = "per-sample mean across up to 1000 seeded blind events"
    summary["difference_centering_sample_size"] = int(mean_indices.size)
    atomic_json(summary_path, summary)


def _local_explanation_destination(output_root, run_directory):
    """Return one stable local-case-study folder per run."""
    batch = batch_root(run_directory)
    relative_run = Path(run_directory).resolve().relative_to(batch)
    return Path(output_root).resolve() / batch.name / relative_run / "tshap_local"


def _complete_local(destination, fingerprint, expected_events):
    required = ("summary.json", "events.csv", "local_attributions.npz")
    if not all((destination / name).is_file() for name in required):
        return False
    try:
        summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
        if summary.get("identity_sha256") != fingerprint:
            return False
        if summary.get("n_explained_events") != expected_events:
            return False
        plots = summary.get("plots", [])
        return len(plots) == expected_events and all((destination / name).is_file() for name in plots)
    except (ValueError, OSError, TypeError):
        return False


def _refresh_presentation(destination):
    from waveform_analysis.reporting.attribution_plots import PLOT_STYLE
    from waveform_analysis.reporting.attribution_artifacts import render_saved
    destination = Path(destination)
    summary_path = destination / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("global_plot", {}).get("style") == PLOT_STYLE
            and all((destination / name).is_file() for name in (
                "global_importance.png", "global_importance.pdf",
                "global_importance.csv", "signed_window_importance.csv"))):
        return True
    with np.load(destination / "attributions.npz", allow_pickle=False) as saved:
        if "mean_waveform_mv" not in saved:
            return False
        time_ps = np.asarray(saved["time_ps"], dtype=np.float64)
        starts = np.asarray(saved["window_starts"], dtype=np.int64)
        scores = np.asarray(saved["raw_window_scores_ps"], dtype=np.float64)
        if scores.ndim == 2:
            scores = scores[:, None, :]
        if not (destination / "signed_window_importance.csv").is_file():
            width = (int(saved["window_samples"].item()) if "window_samples" in saved
                     else _global_plot_context(destination, summary)["window_samples"])
            positive, negative = _signed_means(scores)
            _write_signed_csv(destination, time_ps, starts, positive, negative, width)
        if not (destination / "global_importance.csv").is_file():
            pair = np.mean(np.abs(saved["window_attribution_ps"]), axis=(0, 1))
            roi = (np.mean(np.abs(saved["roi_attribution_ps"]), axis=(0, 1))
                   if "roi_attribution_ps" in saved else None)
            _write_global_importance_csv(destination, time_ps, pair, roi)
    render_saved(destination)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["plot_version"] = GLOBAL_PLOT_VERSION
    atomic_json(summary_path, summary)
    return True

def _explanation_destination(output_root, run_directory):
    """Return one stable TSHAP directory per run; fingerprints belong in metadata only."""
    batch = batch_root(run_directory)
    relative_run = Path(run_directory).resolve().relative_to(batch)
    return Path(output_root).resolve() / batch.name / relative_run / "tshap"


def explain_tshap(
    results=None, *, model_dir=None, models=None, ml_window=None, mode=None,
    cache_root=None, output_root=None, max_events=100,
    window_samples=20, stride_samples=20, predict_batch_size=64, seed=42,
    roi=False, overwrite=False, imputer_components=32,
    imputer_fit_events=2000, imputer_tuning_events=300,
    imputer_slope_points=5, conditional_samples=16, n_baselines=8, logger=None,
):
    """Explain saved regressors using paired exact two-player Shapley values.

    Both detector signals are imputed over the same temporal window in one
    perturbation, yielding one pair-level score independent of model formulation.
    The control cohort fits one joint PPCA over both detector waveforms.
    """
    for name, value in (
        ("max_events", max_events),
        ("window_samples", window_samples),
        ("stride_samples", stride_samples),
        ("predict_batch_size", predict_batch_size),
        ("imputer_components", imputer_components),
        ("imputer_fit_events", imputer_fit_events),
        ("n_baselines", n_baselines),
        ("imputer_tuning_events", imputer_tuning_events),
        ("imputer_slope_points", imputer_slope_points),
    ):
        _validate_positive_int(name, value)
    if imputer_slope_points < 2:
        raise ValueError("imputer_slope_points must be >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("TSHAP seed must be an integer")
    ml_window = effective_window(ml_window, model_dir=model_dir)
    if mode is not None and str(mode).strip().lower() not in {"energy", "timing"}:
        raise ValueError("mode must be 'energy' or 'timing'")
    tshap_version = version("tshap")
    runs, source_path = resolve_run_inputs(results, model_dir)
    if not runs:
        raise ValueError(f"No complete saved-model runs found in {results or model_dir}")
    if output_root is None:
        output_root = (Path.cwd() / "xai").resolve()
        if output_root.is_relative_to(source_path):
            output_root = source_path.parent / "xai"
    else:
        output_root = Path(output_root).expanduser().resolve()
        if output_root == source_path or output_root.is_relative_to(source_path):
            raise ValueError(
                "TSHAP output-root must be outside the supplied results/model directory"
            )

    available = {run["manifest"]["model"] for run in runs}
    if models is not None and set(models) - available:
        raise ValueError(f"Requested models not found: {sorted(set(models) - available)}")

    lookup = PreparedCacheLookup()
    outputs, failures = [], []
    selected_runs = 0

    for run in runs:
        manifest = run["manifest"]
        if models is not None and manifest["model"] not in models:
            continue
        directory = Path(run["directory"])
        try:
            config = resolve_run_config(directory)
            apply_cache(config, cache_root=cache_root)
            if not matches_window(config, ml_window):
                if model_dir is not None:
                    raise ValueError(
                        f"Selected model uses ML window {config.get('window_name')!r}, "
                        f"which does not match requested windows {ml_window!r}"
                    )
                if logger:
                    logger.info(
                        "TSHAP skipped | unselected window=%s | requested=%s | model=%s",
                        config.get("window_name"), ml_window, manifest["model"],
                    )
                continue
            if not matches_mode(config, mode):
                if model_dir is not None:
                    raise ValueError(
                        f"Selected model uses mode {config.get('mode')!r}, "
                        f"which does not match --mode {mode!r}"
                    )
                if logger:
                    logger.info(
                        "TSHAP skipped | unselected mode=%s | requested=%s | model=%s",
                        config.get("mode"), mode, manifest["model"],
                    )
                continue
            selected_runs += 1

            spec = get_model(manifest["model"])
            run_store = RunStore(
                directory
            )
            fitted_model_dir = resolve_model_directory(
                spec, run_store, directory, explicit_model_dir=model_dir is not None
            )
            if not saved_model_complete(spec, fitted_model_dir):
                raise FileNotFoundError(
                    f"Saved model or frozen feature transform missing: {fitted_model_dir}"
                )

            sampling_seed = int(seed)
            settings = {
                "max_events": int(max_events),
                "window_samples": int(window_samples),
                "stride_samples": int(stride_samples),
                "predict_batch_size": int(predict_batch_size),
                "n_baselines": int(n_baselines),
                "seed": sampling_seed,
                "roi": bool(roi),
                "baseline_source": "control",
            }
            identity = {
                "method": "paired_original_reference_shapley",
                "method_version": TSHAP_METHOD_VERSION,
                "upstream_version": tshap_version,
                "final_fit": manifest["stage_fingerprints"]["final_fit"],
                "control": manifest["dataset_populations"]["control"]["analysis_protocol_identity"],
                "blind": manifest["dataset_populations"]["blind"]["analysis_protocol_identity"],
                "model": spec.name,
                "mode": config["mode"],
                "seed": sampling_seed,
                "settings": settings,
            }
            fingerprint = canonical_hash(identity)
            destination = _explanation_destination(output_root, directory)
            if _complete(destination, fingerprint) and not overwrite:
                presentation_ready = _refresh_presentation(destination)
                if presentation_ready:
                    if logger:
                        logger.info("TSHAP | cache hit | %s", destination)
                    outputs.append(destination)
                    continue
                if logger:
                    logger.info(
                        "TSHAP | cached waveform dispersion unavailable; recomputing explained events | %s",
                        destination,
                    )

            control = lookup.find("control", config, manifest)
            blind = lookup.find("blind", config, manifest)
            time_ps = _check_prepared_grids(control, blind, config["mode"])
            if window_samples > time_ps.size:
                raise ValueError("TSHAP window longer than input waveform")

            event_ids = _choose_indices(
                blind.n_events, max_events,
                _selection_seed(sampling_seed, "blind_events"),
            )
            waves = waveform_view(blind, config["mode"], event_ids).materialize()
            if waves.shape[1:] != (2, time_ps.size) or not np.all(np.isfinite(waves)):
                raise ValueError(
                    "Blind TSHAP waveforms must be finite [events, 2 detectors, samples] arrays"
                )

            baselines, baseline_ids = _sample_control_baselines(
                control, config["mode"], n_baselines=n_baselines, seed=sampling_seed
            )
            if logger:
                logger.info("TSHAP reference baselines=%d | %s", len(baselines), spec.name)

            parent = destination.parent
            parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".tshap-", dir=parent))
            try:
                with diagnostic_random_state():
                    fitted = load_fitted_model(
                        spec, fitted_model_dir, run["best"]["parameters"], config
                    )
                    sample_mask = (
                        None if fitted.sample_mask is None
                        else np.asarray(fitted.sample_mask, dtype=bool).copy()
                    )
                    try:
                        predict = lambda x: _predict_bounded(
                            spec, fitted, x, predict_batch_size
                        )
                        original = predict_indices(
                            spec, fitted, blind, config["mode"], event_ids,
                            chunk_size=predict_batch_size,
                        )
                        replay = predict(waves)
                        if not np.allclose(original, replay, atol=1e-4, rtol=1e-6):
                            raise ValueError(
                                "TSHAP model adapter does not reproduce saved inference"
                            )

                        explainer = _new_explainer(
                            window_samples, stride_samples, roi,
                            predict_batch_size, sample_mask=sample_mask,
                        )
                        window_maps = np.empty_like(waves, dtype=np.float64)
                        raw_scores = []
                        window_starts = None
                        roi_maps = np.empty_like(waves, dtype=np.float64) if roi else None
                        for i, pair in enumerate(waves):
                            # The upstream API requires a reference argument, but the
                            # conditional adapter ignores it and imputes this event itself.
                            win, regions = explainer.explain(
                                pair[None, ...], baselines, predict
                            )
                            window_maps[i] = win[0]
                            starts, scores = _raw_window_data(explainer)
                            if window_starts is None:
                                window_starts = starts
                            elif not np.array_equal(window_starts, starts):
                                raise ValueError("Inconsistent TSHAP window positions")
                            raw_scores.append(scores)
                            if roi:
                                roi_maps[i] = regions[0]
                            if logger and (
                                i == 0 or (i + 1) % 10 == 0 or i + 1 == len(waves)
                            ):
                                logger.info(
                                    "TSHAP | %s | %d/%d events",
                                    spec.name, i + 1, len(waves),
                                )
                    finally:
                        del fitted
                        release_training_memory()

                if (
                    not np.all(np.isfinite(window_maps))
                    or (roi and not np.all(np.isfinite(roi_maps)))
                ):
                    raise ValueError("Non-finite TSHAP attribution")
                raw_scores = np.asarray(raw_scores, dtype=np.float64)
                if raw_scores.shape != (
                    len(event_ids), 1, len(window_starts)
                ):
                    raise ValueError("Raw paired TSHAP scores have an invalid event/window shape")
                signed_positive, signed_negative = _signed_means(raw_scores)
                # Both detector maps carry the same pair-level attribution.
                mean_absolute = np.mean(np.abs(window_maps), axis=(0, 1))
                waveform_transform = getattr(
                    blind, f"{mode_family(config['mode'])}_transform"
                )
                if waveform_transform is None:
                    raise ValueError("Missing frozen waveform normalization for mV plotting")
                waveform_mv = np.asarray(
                    waveform_transform.inverse(waves), dtype=np.float64
                )
                if waveform_mv.shape != waves.shape or not np.all(np.isfinite(waveform_mv)):
                    raise ValueError(
                        "Inverse-transformed blind waveforms must be finite and match TSHAP inputs"
                    )
                mean_waveform_mv = np.mean(waveform_mv, axis=0)
                std_waveform_mv = np.std(waveform_mv, axis=0, ddof=0)

                payload = dict(
                    event_id=np.asarray(blind.event_index[event_ids], dtype=np.int64),
                    time_ps=time_ps,
                    window_attribution_ps=window_maps,
                    raw_window_scores_ps=raw_scores,
                    window_starts=np.asarray(window_starts, dtype=np.int64),
                    window_samples=np.asarray(window_samples, dtype=np.int64),
                    mean_waveform_mv=mean_waveform_mv,
                    std_waveform_mv=std_waveform_mv,
                    original_prediction_ps=original,
                )
                if roi:
                    payload["roi_attribution_ps"] = roi_maps
                np.savez_compressed(temporary / "attributions.npz", **payload)

                board_name = _find_board_label(directory, output_root)
                window_name = str(config.get("window_name", directory.parent.name))
                roi_importance = (
                    np.mean(np.abs(roi_maps), axis=(0, 1)) if roi else None
                )
                _write_global_importance_csv(
                    temporary, time_ps, mean_absolute, roi_importance
                )
                _write_signed_csv(
                    temporary, time_ps, window_starts,
                    signed_positive, signed_negative, window_samples,
                )
                _plot_global(
                    temporary, time_ps, mean_absolute, mean_waveform_mv,
                    std_waveform_mv=std_waveform_mv,
                    model_name=spec.name,
                    mode=config["mode"],
                    window_name=window_name,
                    board_name=board_name,
                    n_events=len(event_ids),
                    window_samples=window_samples,
                    window_starts=window_starts,
                    signed_positive=signed_positive,
                    signed_negative=signed_negative,
                )

                atomic_json(temporary / "summary.json", {
                    **identity,
                    "identity_sha256": fingerprint,
                    "plot_version": GLOBAL_PLOT_VERSION,
                    "board": board_name,
                    "window_name": window_name,
                    "imputation": "original_reference_baseline",
                    "n_control_baselines": int(len(baselines)),
                    "control_baseline_event_ids": baseline_ids.tolist(),
                    "tshap_window_samples": int(window_samples),
                    "tshap_stride_samples": int(stride_samples),
                    "n_explained_events": len(event_ids),
                    "waveform_samples": int(len(time_ps)),
                    "formulation": spec.estimator_formulation,
                    "attribution_units": (
                        "ps/sample (window two-player Shapley scores redistributed over samples)"
                    ),
                    "interpretation": (
                        "Original reference-background TSHAP with one paired temporal feature "
                        "and its complement. Both coalitions use the SAME real control baseline; "
                        "exact two-feature Shapley contributions are averaged over references. "
                        "Temporal redistribution is not exact sample-wise Shapley."
                    ),
                    "cohort": "blind",
                    "input_units": "mV (inverse of frozen prepared waveform normalization)",
                    "waveform_dispersion": "not displayed in the unified global plot",
                    "sample_mask_window_filter": _sample_mask_window_summary(
                        sample_mask, len(time_ps), window_samples, stride_samples,
                        window_starts,
                    ),
                    "global_importance_aggregation": {
                        "pair": "mean absolute paired two-player Shapley score across blind events",
                        "signed_windows": "mean positive and negative parts of the single pair-level signed window score",
                        "normalization": "linear colour scale; absolute signed-window contributions in ps per window; original sample-wise exports unchanged",
                    },
                    "global_plot": plot_metadata(),
                    "prediction_equivalence_max_error_ps": float(
                        np.max(np.abs(original - replay))
                    ),
                    "reference": "https://github.com/mlgig/tshap",
                })
                _publish_directory(temporary, destination, overwrite=True)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            outputs.append(destination)
        except Exception as exc:
            failures.append(f"{directory}: {exc}")
            if logger:
                logger.exception("TSHAP failed | %s", directory)

    if selected_runs == 0 and not failures:
        raise ValueError(
            f"No complete model runs match models={models!r}, windows={ml_window!r}, mode={mode!r}"
        )
    if failures:
        raise RuntimeError(
            "Some TSHAP explanations failed; successful results retained:\n"
            + "\n".join(failures)
        )
    return outputs

def explain_tshap_local(
    results=None, *, model_dir=None, models=None, ml_window=None, mode=None,
    cache_root=None, output_root=None, events_per_group=2,
    extreme_margin=0.05, window_samples=20, stride_samples=20,
    predict_batch_size=64, seed=42, overwrite=False, logger=None,
    imputer_components=32, imputer_fit_events=2000,
    imputer_tuning_events=300, imputer_slope_points=5,
    conditional_samples=16, n_baselines=8,
):
    """Explain a small, reproducible set of good/bad and typical blind events.

    Categories use the sign of the predicted correction and signed improvement:
    abs(target) - abs(target - prediction). Good/bad cases are selected near
    improvement quantiles while excluding the outer extreme_margin fraction.
    """
    for name, value in (
        ("events_per_group", events_per_group),
        ("window_samples", window_samples),
        ("stride_samples", stride_samples),
        ("predict_batch_size", predict_batch_size),
        ("conditional_samples", conditional_samples),
    ):
        _validate_positive_int(name, value)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("TSHAP seed must be an integer")
    if not np.isfinite(extreme_margin) or not 0 < extreme_margin < 0.25:
        raise ValueError("extreme_margin must be greater than 0 and less than 0.25")
    if mode is not None and str(mode).strip().lower() not in {"energy", "timing"}:
        raise ValueError("mode must be 'energy' or 'timing'")

    ml_window = effective_window(ml_window, model_dir=model_dir)
    tshap_version = version("tshap")
    runs, source_path = resolve_run_inputs(results, model_dir)
    if not runs:
        raise ValueError(f"No complete saved-model runs found in {results or model_dir}")
    if output_root is None:
        output_root = (Path.cwd() / "xai").resolve()
        if output_root.is_relative_to(source_path):
            output_root = source_path.parent / "xai"
    else:
        output_root = Path(output_root).expanduser().resolve()
        if output_root == source_path or output_root.is_relative_to(source_path):
            raise ValueError("TSHAP output-root must be outside the supplied results/model directory")
    available = {run["manifest"]["model"] for run in runs}
    if models is not None and set(models) - available:
        raise ValueError(f"Requested models not found: {sorted(set(models) - available)}")

    lookup = PreparedCacheLookup()
    outputs, failures = [], []
    selected_runs = 0
    window_imputers = {}
    for run in runs:
        manifest = run["manifest"]
        if models is not None and manifest["model"] not in models:
            continue
        directory = Path(run["directory"])
        try:
            config = resolve_run_config(directory)
            apply_cache(config, cache_root=cache_root)
            if not matches_window(config, ml_window):
                if model_dir is not None:
                    raise ValueError(
                        f"Selected model uses ML window {config.get('window_name')!r}, "
                        f"which does not match requested windows {ml_window!r}"
                    )
                if logger:
                    logger.info(
                        "TSHAP local skipped | unselected window=%s | requested=%s | model=%s",
                        config.get("window_name"), ml_window, manifest["model"],
                    )
                continue
            if not matches_mode(config, mode):
                if model_dir is not None:
                    raise ValueError(
                        f"Selected model uses mode {config.get('mode')!r}, "
                        f"which does not match --mode {mode!r}"
                    )
                if logger:
                    logger.info(
                        "TSHAP local skipped | unselected mode=%s | requested=%s | model=%s",
                        config.get("mode"), mode, manifest["model"],
                    )
                continue
            selected_runs += 1
            spec = get_model(manifest["model"])
            run_store = RunStore(
                directory
            )
            fitted_model_dir = resolve_model_directory(
                spec, run_store, directory, explicit_model_dir=model_dir is not None
            )
            if not saved_model_complete(spec, fitted_model_dir):
                raise FileNotFoundError(
                    f"Saved model or frozen feature transform missing: {fitted_model_dir}"
                )
            settings = dict(
                n_baselines=n_baselines,
                events_per_group=events_per_group,
                extreme_margin=float(extreme_margin),
                window_samples=window_samples,
                stride_samples=stride_samples,
                predict_batch_size=predict_batch_size,
                conditional_samples=conditional_samples,
                seed=int(seed),
                imputer_components=imputer_components,
                imputer_fit_events=imputer_fit_events,
                imputer_tuning_events=imputer_tuning_events,
                imputer_slope_points=imputer_slope_points,
            )
            identity = {
                "method": "paired_original_reference_local_shapley",
                "method_version": 9,
                "upstream_version": tshap_version,
                "final_fit": manifest["stage_fingerprints"]["final_fit"],
                "control": manifest["dataset_populations"]["control"]["analysis_protocol_identity"],
                "blind": manifest["dataset_populations"]["blind"]["analysis_protocol_identity"],
                "model": spec.name,
                "mode": config["mode"],
                "seed": int(seed),
                "settings": settings,
            }
            fingerprint = canonical_hash(identity)
            destination = _local_explanation_destination(output_root, directory)
            if _complete_local(destination, fingerprint, len(LOCAL_GROUP_LABELS) * events_per_group) and not overwrite:
                blind = lookup.find("blind", config, manifest)
                family = mode_family(config["mode"])
                waveform_transform = getattr(blind, f"{family}_transform")
                if waveform_transform is None:
                    raise ValueError("Missing frozen waveform normalization for mV plotting")
                led_threshold_mv = float(blind.manifest["fixed_led_threshold_mV"])
                led_times = getattr(blind, f"{family}_led_time_ps")
                if led_times is None:
                    raise ValueError("Missing frozen LED crossing times for mV plotting")
                with np.load(destination / "local_attributions.npz") as saved:
                    cached_indices = np.asarray(saved["dataset_index"], dtype=np.int64)
                selected_led_times_ps = np.asarray(led_times[cached_indices], dtype=np.float64)
                _refresh_local_presentation(
                    destination,
                    waveform_transform=waveform_transform,
                    led_threshold_mv=led_threshold_mv,
                    baseline_window_ns=config["preprocessing"]["selection"]["baseline_window_ns"],
                    dataset=blind,
                    mode=config["mode"],
                    seed=int(seed),
                    window_name=config.get("window_name"),
                )
                if logger:
                    logger.info("TSHAP local | cache hit | %s", destination)
                outputs.append(destination)
                continue

            control = lookup.find("control", config, manifest)
            blind = lookup.find("blind", config, manifest)
            time_ps = _check_prepared_grids(control, blind, config["mode"])
            if window_samples > time_ps.size:
                raise ValueError("TSHAP window longer than input waveform")
            predictions, targets = _load_materialized_local_predictions(
                run_store, blind, manifest, config["mode"]
            )

            baselines, baseline_ids = _sample_control_baselines(
                control, config["mode"], n_baselines=n_baselines, seed=int(seed)
            )

            parent = destination.parent
            parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".tshap-local-", dir=parent))
            try:
                with diagnostic_random_state():
                    fitted = load_fitted_model(spec, fitted_model_dir, run["best"]["parameters"], config)
                    sample_mask = None if fitted.sample_mask is None else np.asarray(fitted.sample_mask, bool).copy()
                    try:
                        selected, improvement, median_prediction = _select_local_events(
                            predictions, targets, events_per_group=events_per_group,
                            extreme_margin=extreme_margin,
                        )
                        dataset_indices = np.asarray(
                            [item["index"] for item in selected], dtype=np.int64
                        )
                        groups = [item["group"] for item in selected]
                        event_ids = np.asarray(blind.event_index[dataset_indices], dtype=np.int64)
                        waves = waveform_view(
                            blind, config["mode"], dataset_indices
                        ).materialize()
                        family = mode_family(config["mode"])
                        waveform_transform = getattr(blind, f"{family}_transform")
                        if waveform_transform is None:
                            raise ValueError("Missing frozen waveform normalization for mV plotting")
                        raw_waves_mv = np.asarray(waveform_transform.inverse(waves), dtype=np.float64)
                        dataset_mean_difference_mv, dataset_mean_sample_indices = (
                            _dataset_mean_difference_mv(
                                blind, config["mode"], waveform_transform, int(seed),
                                max_events=1000,
                            )
                        )
                        led_threshold_mv = float(blind.manifest["fixed_led_threshold_mV"])
                        led_times = getattr(blind, f"{family}_led_time_ps")
                        if led_times is None:
                            raise ValueError("Missing frozen LED crossing times for mV plotting")
                        selected_led_times_ps = np.asarray(led_times[dataset_indices], dtype=np.float64)
                        baseline_window_ns = config["preprocessing"]["selection"]["baseline_window_ns"]
                        led_baselines_mv = _native_led_baselines(
                            blind, config["mode"], dataset_indices, baseline_window_ns
                        )
                        if not np.isfinite(led_threshold_mv) or not np.all(np.isfinite(selected_led_times_ps)):
                            raise ValueError("LED threshold and crossing times must be finite")
                        selected_predictions = predictions[dataset_indices]
                        selected_targets = targets[dataset_indices]
                        selected_improvements = improvement[dataset_indices]

                        predict = lambda x: _predict_bounded(
                            spec, fitted, x, predict_batch_size
                        )
                        replay = predict(waves)
                        prediction_difference = replay - selected_predictions
                        if not np.allclose(
                            selected_predictions, replay,
                            atol=LOCAL_PREDICTION_REPLAY_ATOL_PS,
                            rtol=LOCAL_PREDICTION_REPLAY_RTOL
                        ):
                            mismatch = {
                                "model": spec.name,
                                "run": str(directory),
                                "max_absolute_difference_ps": float(
                                    np.max(np.abs(prediction_difference))
                                ),
                                "atol_ps": LOCAL_PREDICTION_REPLAY_ATOL_PS,
                                "rtol": LOCAL_PREDICTION_REPLAY_RTOL,
                                "events": [
                                    {
                                        "event_id": int(event_ids[i]),
                                        "saved_model_prediction_ps": float(selected_predictions[i]),
                                        "tshap_replay_prediction_ps": float(replay[i]),
                                        "difference_ps": float(prediction_difference[i]),
                                    }
                                    for i in range(len(event_ids))
                                ],
                            }
                            print(
                                "TSHAP local prediction mismatch before failure:\\n"
                                + json.dumps(mismatch, indent=2),
                                flush=True,
                            )
                            raise ValueError(
                                "TSHAP local adapter does not reproduce saved-model predictions "
                                f"(maximum absolute difference: "
                                f"{mismatch['max_absolute_difference_ps']:.9g} ps)"
                            )

                        explainer = _new_explainer(
                            window_samples, stride_samples, roi=False,
                            predict_batch_size=predict_batch_size, sample_mask=sample_mask,
                        )
                        local_maps = np.empty_like(waves, dtype=np.float64)
                        local_scores = []
                        window_starts = None
                        for i, pair in enumerate(waves):
                            window_map, _ = explainer.explain(
                                pair[None, ...], pair[None, ...], predict
                            )
                            local_maps[i] = window_map[0]
                            starts, scores = _raw_window_data(explainer)
                            if window_starts is None:
                                window_starts = starts
                            elif not np.array_equal(window_starts, starts):
                                raise ValueError("Inconsistent local window positions")
                            local_scores.append(scores)
                            if logger:
                                logger.info(
                                    "TSHAP local | %s | %d/%d | %s | event=%s",
                                    spec.name, i + 1, len(waves), groups[i], event_ids[i],
                                )
                    finally:
                        del fitted
                        release_training_memory()

                if not np.all(np.isfinite(local_maps)):
                    raise ValueError("Non-finite local TSHAP attribution values")

                plot_names = []
                with (temporary / "events.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    writer = csv.writer(stream)
                    writer.writerow([
                        "group", "event_id", "dataset_index", "target_correction_ps",
                        "predicted_correction_ps", "residual_ps", "initial_abs_error_ps",
                        "final_abs_error_ps", "signed_improvement_ps",
                        "median_predicted_correction_ps",
                    ])
                    for i, (group, event_id, dataset_index) in enumerate(
                        zip(groups, event_ids, dataset_indices)
                    ):
                        target_ps = float(selected_targets[i])
                        prediction_ps = float(selected_predictions[i])
                        residual_ps = target_ps - prediction_ps
                        improvement_ps = float(selected_improvements[i])
                        plot_name = f"{group}__event_{int(event_id)}.png"
                        _plot_local_event(
                            temporary / plot_name,
                            time_ps=time_ps,
                            waveform_mv=raw_waves_mv[i],
                            dataset_mean_difference_mv=dataset_mean_difference_mv,
                            led_baseline_mv=led_baselines_mv[i],
                            attribution=local_maps[i],
                            group=group,
                            event_id=int(event_id),
                            target_ps=target_ps,
                            prediction_ps=prediction_ps,
                            improvement_ps=improvement_ps,
                            led_threshold_mv=led_threshold_mv,
                            window_starts=window_starts,
                            window_scores=local_scores[i],
                            window_samples=window_samples,
                            highlight_time_ranges_ns=((-1.5, 2.0),) if str(config.get("window_name", "")).lower() == "wide" else None,
                        )
                        plot_names.append(plot_name)
                        writer.writerow([
                            group, int(event_id), int(dataset_index), target_ps,
                            prediction_ps, residual_ps, abs(target_ps), abs(residual_ps),
                            improvement_ps, median_prediction,
                        ])

                np.savez_compressed(
                    temporary / "local_attributions.npz",
                    event_id=event_ids,
                    dataset_index=dataset_indices,
                    group=np.asarray(groups, dtype="U"),
                    time_ps=time_ps,
                    waveform_normalized=waves,
                    waveform_mv=raw_waves_mv,
                    led_baseline_mv=led_baselines_mv,
                    dataset_mean_difference_mv=dataset_mean_difference_mv,
                    dataset_mean_sample_indices=dataset_mean_sample_indices,
                    led_threshold_mv=np.asarray(led_threshold_mv, dtype=np.float64),
                    led_time_ps=selected_led_times_ps,
                    attribution_ps_per_sample=local_maps,
                    raw_window_scores_ps=np.asarray(local_scores, dtype=np.float64),
                    window_starts=window_starts,
                    window_samples=np.asarray(window_samples, dtype=np.int64),
                    target_correction_ps=selected_targets,
                    predicted_correction_ps=selected_predictions,
                    residual_ps=selected_targets - selected_predictions,
                    signed_improvement_ps=selected_improvements,
                    control_event_id=baseline_ids,
                    median_predicted_correction_ps=np.asarray(median_prediction, dtype=np.float64),
                )
                group_counts = {
                    group: sum(item == group for item in groups)
                    for group in LOCAL_GROUP_LABELS
                }
                atomic_json(temporary / "summary.json", {
                    **identity,
                    "identity_sha256": fingerprint,
                    "plot_version": LOCAL_PLOT_VERSION,
                    "n_explained_events": len(event_ids),
                    "n_events_per_group": events_per_group,
                    "baseline_source": "control",
                    "n_control_baselines": int(len(baselines)),
                    "sample_mask_window_filter": _sample_mask_window_summary(
                        sample_mask, len(time_ps), window_samples, stride_samples, window_starts
                    ),
                    "control_baseline_event_ids": baseline_ids.tolist(),
                    "waveform_samples": int(time_ps.size),
                    "median_predicted_correction_ps": median_prediction,
                    "group_counts": group_counts,
                    "selection": {
                        "correction_sign": "sign of model-predicted correction",
                        "signed_improvement_definition": "abs(target) - abs(target - prediction)",
                        "good_quantiles": [
                            float(1.0 - 2.0 * extreme_margin),
                            float(1.0 - extreme_margin),
                        ],
                        "bad_quantiles": [
                            float(extreme_margin), float(2.0 * extreme_margin),
                        ],
                        "extreme_margin": float(extreme_margin),
                        "typical": "closest predicted corrections to the blind-population median, excluding other selected events",
                    },
                    "plots": plot_names,
                    "attribution_units": "ps/sample (joint pair-level window scores redistributed identically over both detector waveforms)",
                    "importance_protocol": "original background-reference two-player Shapley with paired detector windows",
                    "input_units": "dimensionless min-max-normalized waveform amplitude",
                    "signal_units": "mV (inverse of frozen prepared waveform normalization)",
                    "led_threshold_mV": led_threshold_mv,
                    "led_baseline_source": "original blind-native waveform using the timing pipeline baseline window",
                    "led_reference_line_extent": "waveform start to time zero",
                    "difference_centering": "per-sample mean across up to 1000 seeded blind events",
                    "difference_centering_sample_size": int(dataset_mean_sample_indices.size),
                    "prediction_equivalence_max_error_ps": float(
                        np.max(np.abs(selected_predictions - replay))
                    ),
                    "reference": "https://github.com/mlgig/tshap",
                })
                _publish_directory(temporary, destination, overwrite=True)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            outputs.append(destination)
        except Exception as exc:
            failures.append(f"{directory}: {exc}")
            if logger:
                logger.exception("TSHAP local failed | %s", directory)

    if selected_runs == 0 and not failures:
        raise ValueError(
            f"No complete model runs match models={models!r}, windows={ml_window!r}, mode={mode!r}"
        )
    if failures:
        raise RuntimeError(
            "Some local TSHAP case-study explanations failed; successful results retained:\n"
            + "\n".join(failures)
        )
    return outputs
