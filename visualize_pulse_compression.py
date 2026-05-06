import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from RADAR_config import RADARConfig
from constants import c
from pulse_compression import PulseCompressor
from transmitter import Transmitter


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize pulse-compressed IQ data for a single pulse and the full pulse-range matrix.")
    parser.add_argument(
        "--iq-path",
        default="iq_free_space_clean.npy",
        help="Path to the IQ matrix stored as a NumPy .npy file.",
    )
    parser.add_argument(
        "--pulse-index",
        type=int,
        default=0,
        help="Pulse index to inspect.",
    )
    parser.add_argument(
        "--output-prefix",
        default="pulse_compression",
        help="Prefix for saved plot images.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    cfg = RADARConfig()
    iq_matrix = np.load(args.iq_path)

    compressor = PulseCompressor(cfg, Transmitter(cfg))
    compressed = compressor.compress(iq_matrix)
    range_axis = np.arange(cfg.N_s) * c / (2 * cfg.fs)

    pulse_idx = np.clip(args.pulse_index, 0, iq_matrix.shape[0] - 1)
    single_pulse_mag = np.abs(compressed[pulse_idx])
    full_matrix_mag = np.abs(compressed)

    fig_single, ax_single = plt.subplots(figsize=(12, 5))
    ax_single.plot(range_axis, single_pulse_mag, lw=0.9)
    ax_single.set_title(f"Pulse-Compressed Output for Pulse {pulse_idx}")
    ax_single.set_xlabel("Range (m)")
    ax_single.set_ylabel("Magnitude")
    ax_single.grid(True, alpha=0.3)
    fig_single.tight_layout()
    single_path = f"{args.output_prefix}_single_pulse.png"
    fig_single.savefig(single_path, dpi=160)
    plt.close(fig_single)

    fig_full, ax_full = plt.subplots(figsize=(12, 7))
    image = ax_full.imshow(
        full_matrix_mag,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=[range_axis[0], range_axis[-1], 0, iq_matrix.shape[0] - 1],
    )
    cbar = fig_full.colorbar(image, ax=ax_full)
    cbar.set_label("Magnitude")
    ax_full.set_title("Pulse-Compressed Output for Entire Data")
    ax_full.set_xlabel("Range (m)")
    ax_full.set_ylabel("Pulse Index")
    fig_full.tight_layout()
    full_path = f"{args.output_prefix}_full_matrix.png"
    fig_full.savefig(full_path, dpi=160)
    plt.close(fig_full)

    print(f"Saved single-pulse plot to: {single_path}")
    print(f"Saved full pulse-range plot to: {full_path}")


if __name__ == "__main__":
    main()
