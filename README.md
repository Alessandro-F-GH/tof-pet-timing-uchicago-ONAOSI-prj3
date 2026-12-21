# TOF-PET waveform timing analysis

Python analysis for the ONAOSI / University of Chicago TOF-PET project. The main workflow studies coincidence timing corrections from two-detector digitized waveforms, with leading-edge discrimination (LED) as the reference.

## Repository

- [waveform_analysis](waveform_analysis/README.md): waveform preparation, correction models, cross-validation, blind evaluation, reporting, and interpretability.
- `janus_data_analysis`: Janus / Pico-TDC timing analyses.
- `trc_converter`: oscilloscope trace conversion.
- `utils_fit`: fitting utilities.
- `presentation`: research material.

Acquisition ROOT files are not included. Set their local paths in the dataset configurations before running an experiment.
