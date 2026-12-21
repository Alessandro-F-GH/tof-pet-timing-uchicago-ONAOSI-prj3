"""Temporal scan geometry and shared-Ridge Development-only selection tests."""
import numpy as np
import pytest

from waveform_analysis.analysis.temporal_windows.linear_window_scan import (
    temporal_windows, selected_indices, _shared_difference, _choose_alpha,
)
from waveform_analysis.data.splits import make_cv_split


def test_default_fixed_windows_are_nonoverlapping_and_progressive():
    windows = temporal_windows(-2, 3, 1)
    progressive = [row for row in windows if row[0] == "progressive"]
    fixed = [row for row in windows if row[0] == "fixed"]
    assert len(progressive) == len(fixed) == 5
    assert progressive[0] == ("progressive", -2.0, -1.0)
    assert progressive[-1] == ("progressive", -2.0, 3.0)
    assert fixed == [
        ("fixed", -2.0, -1.0), ("fixed", -1.0, 0.0),
        ("fixed", 0.0, 1.0), ("fixed", 1.0, 2.0),
        ("fixed", 2.0, 3.0),
    ]
    for first, second in zip(fixed[:-1], fixed[1:]):
        assert first[2] == second[1]


def test_onishi_progressive_anchor_and_full_wide_fixed_scan():
    windows = temporal_windows(
        -2.0, 5.0, 1.0, progressive_start_ns=-1.5,
        progressive_initial_end_ns=2.0,
    )
    progressive = [row for row in windows if row[0] == "progressive"]
    fixed = [row for row in windows if row[0] == "fixed"]
    assert progressive[0] == ("progressive", -1.5, 2.0)
    assert progressive[-1] == ("progressive", -1.5, 5.0)
    assert fixed[0] == ("fixed", -2.0, -1.0)
    assert fixed[-1] == ("fixed", 4.0, 5.0)
    assert len(fixed) == 7


def test_explicit_width_overrides_default_without_changing_step():
    fixed = [x for x in temporal_windows(0, 5, 1, 2.0) if x[0] == "fixed"]
    assert len(fixed) == 4
    assert fixed[0] == ("fixed", 0.0, 2.0)
    assert fixed[1] == ("fixed", 1.0, 3.0)


def test_frozen_mask_and_right_open_intervals_do_not_overlap():
    t = np.arange(-2000, 3001, 12.5)
    frozen = np.ones(len(t), dtype=bool)
    frozen[(t >= 0) & (t < 1000)] = False
    first = selected_indices(t, frozen, -2, -1)
    second = selected_indices(t, frozen, -1, 0)
    third = selected_indices(t, frozen, 0, 1)
    assert first.size == second.size == 80
    assert third.size == 0
    assert not np.intersect1d(first, second).size
    end = selected_indices(t, frozen, 2, 3, last_edge=True)
    assert t[end[-1]] == 3000.


def test_scan_rejects_bad_geometry():
    with pytest.raises(ValueError):
        temporal_windows(1, 1)
    with pytest.raises(ValueError):
        temporal_windows(-2, 3, 0)
    with pytest.raises(ValueError):
        temporal_windows(-2, 3, 1, 6)


def test_shared_difference_uses_only_requested_columns():
    class Dataset:
        energy_windows = np.array([
            [[1., 4., 5.], [2., 1., 3.]],
            [[4., 3., 8.], [1., 7., 2.]],
        ], dtype=np.float32)
    x = _shared_difference(Dataset(), "energy_to_energy", np.array([0, 2]))
    np.testing.assert_array_equal(x, [[-1., 2.], [3., 6.]])
    assert x.dtype == np.float32


def test_alpha_selection_is_based_on_development_only(monkeypatch):
    # Only replace the metric estimator for a small synthetic population;
    # all CV, model fitting and parameter selection remain real.
    from waveform_analysis.analysis.temporal_windows import linear_window_scan
    def fake_metrics(residuals, fit_cfg, *, seed):
        values = np.asarray(residuals, dtype=np.float64)
        score = float(np.sqrt(np.mean(values ** 2)))
        return {"rmse_ps": score, "ctr_ps": score}
    monkeypatch.setattr(linear_window_scan, "metric_values", fake_metrics)
    rng = np.random.default_rng(19)
    n = 72
    x = rng.normal(size=(n, 5)).astype(np.float32)
    y = 4 * x[:, 0] - x[:, 1] + rng.normal(scale=.1, size=n)
    cv = {
        "metric": "rmse",
        "pruning": {
            "enabled": False, "startup_complete_candidates": 1,
            "min_folds_before_prune": 1, "max_degradation_ps": 5,
            "prune_if_worse_than_led": False, "led_max_degradation_ps": 0,
        },
    }
    split = make_cv_split(n, population_identity="development", batch_seed=5,
                          n_folds=3, shuffle=True)
    alpha, score = _choose_alpha(x, y, split, [0.01, 10.0], cv, {}, 5, 2000)
    assert alpha in (0.01, 10.0)
    assert np.isfinite(score)


def test_scan_elapsed_label():
    from waveform_analysis.analysis.temporal_windows.linear_window_scan import _elapsed_label
    assert _elapsed_label(0) == "0m00s"
    assert _elapsed_label(85) == "1m25s"
    assert _elapsed_label(3705) == "1h01m45s"


def test_explicit_progressive_ends_replace_uniform_scan():
    windows = temporal_windows(
        -2, 50, 1, progressive_start_ns=-1.5,
        progressive_initial_end_ns=2,
        progressive_ends_ns=[2, 3.5, 6, 10, 20, 50],
        scan_kind="progressive",
    )
    assert windows == [
        ("progressive", -1.5, 2.0),
        ("progressive", -1.5, 3.5),
        ("progressive", -1.5, 6.0),
        ("progressive", -1.5, 10.0),
        ("progressive", -1.5, 20.0),
        ("progressive", -1.5, 50.0),
    ]


@pytest.mark.parametrize("ends", [
    [], [2, 2], [5, 4], [1.5, 3], [2, 51],
    [2, float("nan")], [2, float("inf")],
])
def test_invalid_explicit_progressive_ends_rejected(ends):
    with pytest.raises(ValueError, match="Progressive ends"):
        temporal_windows(-2, 50, 1,
                         progressive_start_ns=-1.5,
                         progressive_initial_end_ns=2,
                         progressive_ends_ns=ends, scan_kind="progressive")


def test_cli_custom_progressive_limits():
    from waveform_analysis.cli import _parser
    args = _parser().parse_args([
        "scan-linear-window", "--results", "results",
        "--scan-kind", "progressive", "--progressive-ends-ns",
        "2", "4", "8", "15", "50",
    ])
    assert args.scan_kind == "progressive"
    assert args.progressive_ends_ns == [2., 4., 8., 15., 50.]



def test_consolidated_scan_csv_resume_and_atomic_rewrite(tmp_path):
    from waveform_analysis.analysis.temporal_windows.linear_window_scan import (
        _window_key, _read_scan_csv, _write_scan_csv,
    )
    path = tmp_path / "window_scan.csv"
    rows = {
        _window_key("fixed", 0, 1): {
            "identity": "science", "kind": "fixed", "start_ns": 0.,
            "end_ns": 1., "n_samples": 80, "ridge_alpha": .01,
            "cv_score_ps": 55., "ctr_ps": 54., "ctr_bootstrap_std_ps": .7,
            "led_ctr_ps": 62., "n_events_test": 900,
        },
    }
    _write_scan_csv(path, rows)
    loaded = _read_scan_csv(path)
    assert set(loaded) == set(rows)
    assert loaded[_window_key("fixed", 0, 1)]["identity"] == "science"
    assert loaded[_window_key("fixed", 0, 1)]["ctr_ps"] == 54.
    rows[_window_key("progressive", -1.5, 2)] = {
        **next(iter(rows.values())), "kind": "progressive",
        "start_ns": -1.5, "end_ns": 2.,
    }
    _write_scan_csv(path, rows)
    assert len(_read_scan_csv(path)) == 2
    assert not list(tmp_path.glob(".window_scan_*.csv"))


def test_legacy_per_window_json_migration(tmp_path):
    import json
    from waveform_analysis.core.io import canonical_hash
    from waveform_analysis.analysis.temporal_windows.linear_window_scan import (
        _migrate_legacy_scan, _remove_legacy_files,
    )
    scientific = {"run": "example", "seed": 42}
    old_settings = {**scientific, "scan_kind": "both", "step_ns": 1.}
    old_identity = canonical_hash(old_settings)
    (tmp_path / "settings.json").write_text(json.dumps({
        **old_settings, "identity": old_identity,
    }))
    (tmp_path / "fixed_0.0000_1.0000.json").write_text(json.dumps({
        "identity": old_identity, "kind": "fixed",
        "start_ns": 0., "end_ns": 1., "ctr_ps": 55.,
    }))
    new_identity = canonical_hash(scientific)
    rows = _migrate_legacy_scan(tmp_path, new_identity, scientific)
    assert len(rows) == 1
    assert next(iter(rows.values()))["identity"] == new_identity
    _remove_legacy_files(tmp_path)
    assert not list(tmp_path.glob("*.json"))
