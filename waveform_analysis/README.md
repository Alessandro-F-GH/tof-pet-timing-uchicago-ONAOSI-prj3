# Waveform timing analysis

Prepare paired detector signals, select an LED reference, train timing corrections with cross-validation and evaluate them on independent blind data. Run the Bash examples from the repository root.

## Installation and data

```bash
python -m pip install -r waveform_analysis/requirements.txt
python -m waveform_analysis.cli --help
```

For TSHAP use `requirements-xai.txt` in the same directory. It includes the main requirements.

Acquisitions are too large to distribute here. Convert oscilloscope traces with the [TRC converter](../trc_converter/README.md). The ROOT tree `events` contains event identifiers (`event_index`, `event_id`, `source_file_id`), signed ADC samples (`samples_ch1`, etc.) and per-channel calibration arrays (`vertical_gain_v_per_count`, `vertical_offset_v`, `horizontal_interval_s`, `horizontal_offset_s`).

Set the control, development and blind files, channel numbers (starting at 1) and polarities in the batch and linked dataset files. Use absolute ROOT paths or paths relative to `waveform_analysis/`. JSON references are relative to the referring file.

## Run a batch

```bash
B=waveform_analysis/config/batches
P="$B/test_ridge.json"
C="$PWD/cache/test_ridge"
python -m waveform_analysis.cli check-batch --config "$P"
python -m waveform_analysis.cli prepare-cache --config "$P" --cache-root "$C"
python -m waveform_analysis.cli batch --config "$P" --cache-root "$C"
```

Cache preparation is optional. Repeat the batch command to resume. Choose separate result and cache directories for different datasets or protocols.

| Preset | Selection |
| --- | --- |
| `test_ridge.json` | Direct and shared Ridge, energy and timing, Onishi (−1.5 to 2 ns) |
| `UC_original.json`, `FBK_original.json` | Original signals, energy, wide (−2 to 60 ns) |
| `UC_filtered.json`, `FBK_filtered.json` | Fifth-order 2 GHz low-pass comparison, energy and timing, Onishi and wide (−2 to 50 ns) |

Edit `sweep` to choose models, modes and named windows in ns. Edit `protocol` and the referenced preprocessing file to change analysis settings. The presets are examples. For the separate FBK combined-transform run, copy the FBK original preset, select only `direct_multirocket_rdst`, change `protocol.cross_validation.pruning.max_degradation_ps` from 3 to 5 and choose a new results folder.

## Saved results and explanations

The following examples use the UC filtered batch. Point `R` and `C` to the corresponding results and cache. Use `report` to regenerate figures without retraining. The window scan refits shared Ridge on development data.

```bash
R=waveform_analysis/results/UC/filtered
C="$PWD/cache/UC_filtered"
M="$R/energy/wide/shared_linear_ridge"
python -m waveform_analysis.cli report "$R"
python -m waveform_analysis.cli explain-linear-shap-global --model-dir "$M" --cache-root "$C" --max-events 1000 --group-samples 80 --output-root figures/linear
python -m waveform_analysis.cli scan-linear-window --results "$R" --mode energy --window wide --step-ns 1 --progressive-start-ns -1.5 --progressive-initial-end-ns 2 --cache-root "$C"
```

Linear SHAP is sufficient for the linear models and was used in the thesis. Use `explain-linear-shap-local` for individual events. TSHAP and its deletion benchmark were designed for models using time-series transformations and were not used in the thesis.

```bash
T="$R/energy/wide/direct_rdst"
python -m waveform_analysis.cli benchmark-imputers --results "$R" --modes energy --window wide --cache-root "$C" --output-root figures/imputers
python -m waveform_analysis.cli explain-tshap --model-dir "$T" --cache-root "$C" --window-samples 20 --stride-samples 20
python -m waveform_analysis.cli benchmark-tshap-deletion --model-dir "$T" --cache-root "$C" --output-root figures/deletion
```

Use `explain-tshap-local` for individual events. See `--help` for imputer reuse and `benchmark-linear-shap-deletion` for deletion using a saved global ranking.

## Independent analyses

```bash
python -m waveform_analysis.analysis.conditional_heatmaps.plot_conditional_target_heatmaps --model-dir "$M" --cache-root "$C" --output-root figures/heatmaps
python -m waveform_analysis.analysis.multithreshold_led.evaluate_multithreshold_led --model-dir "$M" --cache-root "$C" --output-root figures/led
python -m waveform_analysis.analysis.residual_statistics.check_core_normality --help
```

### Instrumental artefact figures

The commands below generate grouped waveform tails, phase dependence and a filter comparison (thesis figures 5.5–5.7). Use the matching FBK development predictions and cache. For the UC trace, choose an entry with an LED crossing and adjust the example threshold and zoom.

```bash
A=waveform_analysis.analysis.instrumental_artifact
F=waveform_analysis/results/FBK/original/energy/wide/direct_multirocket_rdst
python -m "$A.plot_prediction_grouped_tails" --fbk-energy "$F/artifacts/development_predictions.npz" --fbk-root waveform_analysis/processed_data/10-05/48V-R1.root --output-root figures/tails
python -m "$A.group_saved_predictions_by_peak_frequency_phase" --model-dir "$F" --cache-root "$PWD/cache/FBK_original" --output-root figures/phase --min-cell-events 20 --max-events 0
python -m "$A.plot_filter_effect" --root waveform_analysis/processed_data/10-03/48V-R1.root --config waveform_analysis/config/preprocessing/UC_lowpass_2GHz.json --entry 0 --channel 1 --threshold-mv 10 --zoom-ns 25 29 --output figures/filter.pdf
```
