import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from IQGenerator import IQGenerator
from RADAR_config import RADARConfig
from Scene import Scene
from Target import Target
from constants import c
from pulse_compression import PulseCompressor
from transmitter import Transmitter


def default_scene() -> Scene:
    return Scene.free_space(
        targets=[
            Target(R=1000, vr=24, sigma=1.0, name="drone"),
            Target(R=2500, vr=-10, sigma=10.0, name="vehicle"),
            Target(R=4000, vr=0, sigma=5.0, name="static"),
        ],
        name="free_space_test",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a pulse-compressed range-Doppler map and annotate target peaks.")
    parser.add_argument(
        "--iq-path",
        default="iq_free_space_clean.npy",
        help="Path to the IQ matrix stored as a NumPy .npy file.",
    )
    parser.add_argument(
        "--output-path",
        default="range_doppler_map_clean.png",
        help="Path for the saved plot image.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Generate IQ from the default scene instead of loading an existing file.",
    )
    parser.add_argument(
        "--with-noise",
        action="store_true",
        help="Only used with --regenerate. Adds receiver noise during generation.",
    )
    parser.add_argument(
        "--max-peaks",
        type=int,
        default=6,
        help="Maximum number of detected peaks to annotate.",
    )
    return parser


def load_iq(args, cfg: RADARConfig, scene: Scene) -> np.ndarray:
    if args.regenerate:
        tx = Transmitter(cfg)
        generator = IQGenerator(cfg, tx, scene)
        return generator.generate(with_noise=args.with_noise)
    return np.load(args.iq_path)


def compute_range_doppler_map(iq_matrix: np.ndarray, cfg: RADARConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    compressor = PulseCompressor(cfg, Transmitter(cfg))
    compressed = compressor.compress(iq_matrix)

    slow_time_window = np.hanning(cfg.N_pulse).astype(np.float32)[:, None]
    doppler_cube = np.fft.fftshift(
        np.fft.fft(compressed * slow_time_window, axis=0),
        axes=0,
    )

    magnitude = np.abs(doppler_cube)
    magnitude_db = 20 * np.log10(magnitude + 1e-12)

    range_axis = np.arange(cfg.N_s) * c / (2 * cfg.fs)
    doppler_freq_axis = np.fft.fftshift(np.fft.fftfreq(cfg.N_pulse, d=cfg.PRI))
    velocity_axis = doppler_freq_axis * cfg.wavelength / 2

    return magnitude_db, range_axis, velocity_axis


def detect_peaks(magnitude_db: np.ndarray, range_axis: np.ndarray, velocity_axis: np.ndarray, max_peaks: int) -> list[dict]:
    work = magnitude_db.copy()
    peaks = []
    vel_guard = 5
    rng_guard = 25

    for _ in range(max_peaks):
        flat_idx = int(np.argmax(work))
        peak_value = float(work.flat[flat_idx])
        if not np.isfinite(peak_value):
            break

        vel_idx, rng_idx = np.unravel_index(flat_idx, work.shape)
        peaks.append(
            {
                "vel_idx": vel_idx,
                "rng_idx": rng_idx,
                "velocity_mps": float(velocity_axis[vel_idx]),
                "range_m": float(range_axis[rng_idx]),
                "power_db": peak_value,
            }
        )

        v0 = max(0, vel_idx - vel_guard)
        v1 = min(work.shape[0], vel_idx + vel_guard + 1)
        r0 = max(0, rng_idx - rng_guard)
        r1 = min(work.shape[1], rng_idx + rng_guard + 1)
        work[v0:v1, r0:r1] = -np.inf

    return peaks


def match_expected_targets(
    magnitude_db: np.ndarray,
    range_axis: np.ndarray,
    velocity_axis: np.ndarray,
    scene: Scene,
) -> list[dict]:
    matches = []
    for target in scene.targets:
        range_idx = int(np.argmin(np.abs(range_axis - target.R)))
        vel_idx = int(np.argmin(np.abs(velocity_axis - target.vr)))
        vel_slice = slice(max(0, vel_idx - 3), min(len(velocity_axis), vel_idx + 4))
        rng_slice = slice(max(0, range_idx - 6), min(len(range_axis), range_idx + 7))

        local = magnitude_db[vel_slice, rng_slice]
        local_idx = int(np.argmax(local))
        local_vel_idx, local_rng_idx = np.unravel_index(local_idx, local.shape)

        peak_vel_idx = vel_slice.start + local_vel_idx
        peak_rng_idx = rng_slice.start + local_rng_idx
        matches.append(
            {
                "name": target.name,
                "expected_range_m": float(target.R),
                "expected_velocity_mps": float(target.vr),
                "range_m": float(range_axis[peak_rng_idx]),
                "velocity_mps": float(velocity_axis[peak_vel_idx]),
                "power_db": float(magnitude_db[peak_vel_idx, peak_rng_idx]),
                "range_error_m": float(range_axis[peak_rng_idx] - target.R),
                "velocity_error_mps": float(velocity_axis[peak_vel_idx] - target.vr),
                "vel_idx": peak_vel_idx,
                "rng_idx": peak_rng_idx,
            }
        )

    return matches


def plot_range_doppler_map(
    magnitude_db: np.ndarray,
    range_axis: np.ndarray,
    velocity_axis: np.ndarray,
    detected_peaks: list[dict],
    target_matches: list[dict],
    output_path: str,
):
    fig, ax = plt.subplots(figsize=(13, 7))
    image = ax.imshow(
        magnitude_db,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[range_axis[0], range_axis[-1], velocity_axis[0], velocity_axis[-1]],
    )
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Magnitude (dB)")

    ax.set_title("Pulse-Compressed Range-Doppler Map")
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Radial Velocity (m/s)")

    for peak in detected_peaks:
        ax.plot(peak["range_m"], peak["velocity_mps"], "wo", ms=6, mec="black", mew=0.8)

    for match in target_matches:
        ax.plot(match["range_m"], match["velocity_mps"], "cx", ms=8, mew=1.5)
        ax.annotate(
            f'{match["name"]}\nR={match["range_m"]:.1f} m\nv={match["velocity_mps"]:.1f} m/s',
            xy=(match["range_m"], match["velocity_mps"]),
            xytext=(8, 8),
            textcoords="offset points",
            color="white",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "black", "alpha": 0.45, "ec": "white", "lw": 0.4},
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def print_peak_summary(detected_peaks: list[dict], target_matches: list[dict]):
    print("Detected strongest peaks:")
    for idx, peak in enumerate(detected_peaks, start=1):
        print(
            f"  {idx}. range={peak['range_m']:.1f} m, "
            f"velocity={peak['velocity_mps']:.2f} m/s, power={peak['power_db']:.2f} dB"
        )

    print()
    print("Target peak matches:")
    for match in target_matches:
        print(
            f"  {match['name']}: detected at range={match['range_m']:.1f} m "
            f"(error {match['range_error_m']:+.2f} m), velocity={match['velocity_mps']:.2f} m/s "
            f"(error {match['velocity_error_mps']:+.2f} m/s), power={match['power_db']:.2f} dB"
        )


def main():
    args = build_arg_parser().parse_args()

    cfg = RADARConfig()
    scene = default_scene()
    iq_matrix = load_iq(args, cfg, scene)

    magnitude_db, range_axis, velocity_axis = compute_range_doppler_map(iq_matrix, cfg)
    detected_peaks = detect_peaks(magnitude_db, range_axis, velocity_axis, args.max_peaks)
    target_matches = match_expected_targets(magnitude_db, range_axis, velocity_axis, scene)

    plot_range_doppler_map(
        magnitude_db,
        range_axis,
        velocity_axis,
        detected_peaks,
        target_matches,
        args.output_path,
    )
    print_peak_summary(detected_peaks, target_matches)
    print()
    print(f"Saved plot to: {args.output_path}")


if __name__ == "__main__":
    main()
