"""Show a native trace before and after the configured low-pass filter."""
import argparse
import json
from pathlib import Path

import numpy as np

from waveform_analysis.data.root_io import iterate_energy_chunks
from waveform_analysis.signal.filtering import filter_native_waveform
from waveform_analysis.signal.pulses import decode_oriented
from .plot_prediction_grouped_tails import first_crossing_sample


def plot_trace(signal, dt_s, config, threshold, zoom, output):
    import matplotlib.pyplot as plt

    crossing = first_crossing_sample(signal, threshold)
    if crossing is None:
        raise ValueError("No rising LED crossing in this entry")
    filtered = filter_native_waveform(signal, dt_s, config)
    t = (np.arange(len(signal)) - crossing) * dt_s * 1e9
    tail = (t >= zoom[0]) & (t <= zoom[1])
    if tail.sum() < 2:
        raise ValueError("Choose a zoom interval containing at least two samples")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), constrained_layout=True)
    for ax, mask in [(axes[0], slice(None)), (axes[2], tail)]:
        ax.plot(t[mask], signal[mask], label="Original")
        ax.plot(t[mask], filtered[mask], label="Filtered")
        ax.set_ylabel("Amplitude (mV)")
    axes[0].legend()
    axes[1].plot(t, signal - filtered)
    axes[1].set_ylabel("Difference (mV)")
    for ax in axes:
        ax.set_xlabel("Time relative to original LED (ns)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--entry", type=int, required=True)
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--threshold-mv", type=float, required=True)
    parser.add_argument("--zoom-ns", nargs=2, type=float, default=(25, 29))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not config.get("lowpass", {}).get("enabled"):
        parser.error("Choose a preprocessing configuration with lowpass enabled")
    if args.entry < 0 or args.channel < 1:
        parser.error("Entry numbers start at zero and channel numbers at one")
    row = args.entry
    for chunk in iterate_energy_chunks(
        args.root, energy_channels_one_based=(args.channel, args.channel),
        step_size=256, entry_stop=args.entry + 1,
    ):
        if row >= len(chunk.event_index):
            row -= len(chunk.event_index)
            continue
        signal = decode_oriented(chunk.samples[0][row], chunk.vertical_gain_v_per_count[row, 0],
                                 chunk.vertical_offset_v[row, 0], args.polarity)
        plot_trace(signal, chunk.horizontal_interval_s[row, 0], config,
                   args.threshold_mv, args.zoom_ns, args.output)
        return
    parser.error("Entry does not exist")


if __name__ == "__main__":
    main()
