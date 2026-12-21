"""Custom labels and intervals must work outside the example batches."""
import sys
import subprocess

from waveform_analysis.cli import _parser
from waveform_analysis.analysis.temporal_windows.linear_window_scan import temporal_windows


def test_custom_window_and_optional_explainers():
    parser = _parser()
    for command in ("explain-linear-shap-global", "explain-tshap"):
        args = parser.parse_args([command, "--results", "example", "--windows", "late"])
        assert args.windows == ["late"]
    args = parser.parse_args(["scan-linear-window", "--results", "example", "--window", "late",
                              "--progressive-start-ns", "4", "--progressive-initial-end-ns", "5"])
    assert args.window == "late"
    assert temporal_windows(4, 7, progressive_start_ns=args.progressive_start_ns,
                            progressive_initial_end_ns=args.progressive_initial_end_ns,
                            scan_kind="progressive")[0] == ("progressive", 4, 5)
    assert temporal_windows(4, 5, step_ns=2, width_ns=1, scan_kind="fixed") == [("fixed", 4, 5)]


def test_linear_shap_does_not_import_tshap():
    subprocess.run([sys.executable, "-c",
        "import sys; import waveform_analysis.xai.linear_shap; "
        "assert 'tshap' not in sys.modules and 'waveform_analysis.xai.tshap' not in sys.modules"],
        check=True)
