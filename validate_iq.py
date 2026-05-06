import argparse
from dataclasses import dataclass

import numpy as np

from IQGenerator import IQGenerator
from RADAR_config import RADARConfig
from Scene import Scene
from Target import Target
from constants import c
from pulse_compression import PulseCompressor
from transmitter import Transmitter


@dataclass
class ValidationResult:
    name: str
    range_m: float
    velocity_mps: float
    delay_sample: int
    raw_amplitude_measured: float
    raw_amplitude_expected: float
    phase_step_measured: float
    phase_step_expected: float
    compressed_peak_sample: int
    compressed_peak_range_m: float
    range_error_m: float


def default_scene() -> Scene:
    return Scene.free_space(
        targets=[
            Target(R=1000, vr=24, sigma=1.0, name="drone"),
            Target(R=2500, vr=-10, sigma=10.0, name="vehicle"),
            Target(R=4000, vr=0, sigma=5.0, name="static"),
        ],
        name="free_space_test",
    )


def measure_target(cfg: RADARConfig, iq_matrix: np.ndarray, compressed: np.ndarray, target: Target) -> ValidationResult:
    delay = target.delay_sample(cfg)
    expected_amp = abs(target.echo_phasor(cfg))
    measured_amp = float(np.mean(np.abs(iq_matrix[0, delay:delay + 5])))

    pulse_samples = iq_matrix[:8, delay]
    unwrapped = np.unwrap(np.angle(pulse_samples))
    phase_step_measured = float(np.mean(np.diff(unwrapped)))
    phase_step_expected = float(4 * np.pi * target.vr * cfg.PRI / cfg.wavelength)

    search_radius = max(4, cfg.N_samples_pulse // 2)
    start = max(0, delay - search_radius)
    stop = min(cfg.N_s, delay + search_radius + 1)
    local_peak = np.argmax(np.abs(compressed[0, start:stop]))
    peak_sample = int(start + local_peak)
    peak_range = peak_sample * c / (2 * cfg.fs)

    return ValidationResult(
        name=target.name,
        range_m=target.R,
        velocity_mps=target.vr,
        delay_sample=delay,
        raw_amplitude_measured=measured_amp,
        raw_amplitude_expected=float(expected_amp),
        phase_step_measured=phase_step_measured,
        phase_step_expected=phase_step_expected,
        compressed_peak_sample=peak_sample,
        compressed_peak_range_m=peak_range,
        range_error_m=peak_range - target.R,
    )


def validate_iq(iq_matrix: np.ndarray, cfg: RADARConfig, scene: Scene) -> list[ValidationResult]:
    tx = Transmitter(cfg)
    compressor = PulseCompressor(cfg, tx)
    compressed = compressor.compress(iq_matrix)
    return [measure_target(cfg, iq_matrix, compressed, target) for target in scene.targets]


def print_results(results: list[ValidationResult], cfg: RADARConfig):
    print(f"ADC sample spacing: {c / (2 * cfg.fs):.3f} m")
    print(f"Theoretical compressed range resolution: {cfg.range_res:.3f} m")
    print(f"Samples per pulse: {cfg.N_samples_pulse}")
    print()
    print(
        f"{'Target':<10} {'Raw amp':>12} {'Expected':>12} {'dPhi':>12} "
        f"{'Expected':>12} {'Peak range':>12} {'Err(m)':>10}"
    )
    print("-" * 84)
    for result in results:
        print(
            f"{result.name:<10} "
            f"{result.raw_amplitude_measured:>12.4e} "
            f"{result.raw_amplitude_expected:>12.4e} "
            f"{result.phase_step_measured:>12.4f} "
            f"{result.phase_step_expected:>12.4f} "
            f"{result.compressed_peak_range_m:>12.3f} "
            f"{result.range_error_m:>10.3f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate generated IQ data and pulse compression output.")
    parser.add_argument(
        "--iq-path",
        default="iq_free_space_clean.npy",
        help="Path to the IQ matrix stored as a NumPy .npy file.",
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
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = RADARConfig()
    scene = default_scene()

    if args.regenerate:
        tx = Transmitter(cfg)
        generator = IQGenerator(cfg, tx, scene)
        iq_matrix = generator.generate(with_noise=args.with_noise)
    else:
        iq_matrix = np.load(args.iq_path)

    results = validate_iq(iq_matrix, cfg, scene)
    print_results(results, cfg)


if __name__ == "__main__":
    main()
