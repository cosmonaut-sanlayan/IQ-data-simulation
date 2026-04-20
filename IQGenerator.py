# IQGenerator.py
import numpy as np
from RADAR_config import RADARConfig
from transmitter import Transmitter
from Scene import Scene


class IQGenerator:
    """
    Generates the IQ data matrix for a given scene.
    
    Output shape: [N_pulse × N_s]  complex64
      axis 0 → slow time (pulse index)
      axis 1 → fast time (range sample)
    """

    def __init__(self, cfg: RADARConfig, transmitter: Transmitter, scene: Scene):
        self.cfg         = cfg
        self.transmitter = transmitter
        self.scene       = scene

    def generate(self, with_noise: bool = True) -> np.ndarray:
        """
        Run the pulse loop and return the IQ matrix.
 
        Parameters
        ----------
        with_noise : if True, adds complex Gaussian thermal noise

        Returns
        -------
        IQ_matrix : np.ndarray, shape [N_pulse × N_s], dtype complex64
        """
        cfg   = self.cfg
        pulse = self.transmitter.generate_waveform()   # shape (N_samples_pulse,)

        # pre-compute echo phasors — these don't change pulse to pulse
        phasors = [t.echo_phasor(cfg) for t in self.scene.targets]

        # noise standard deviation per sample
        noise_std = np.sqrt(cfg.noise_power / 2) if with_noise else 0.0

        # initialise output matrix
        IQ_matrix = np.zeros((cfg.N_pulse, cfg.N_s), dtype=np.complex64)

        print(f"[IQGenerator] generating {cfg.N_pulse} pulses × {cfg.N_s} samples")
        print(f"[IQGenerator] scene      : {self.scene.name}")
        print(f"[IQGenerator] targets    : {len(self.scene.targets)}")
        print(f"[IQGenerator] noise      : {'ON' if with_noise else 'OFF'}")

        # ── main pulse loop ───────────────────────────────────────────────────
        for m in range(cfg.N_pulse):

            rx = np.zeros(cfg.N_s, dtype=np.complex128)   # accumulator, high precision

            # ── target loop ──────────────────────────────────────────────────
            for target, phasor in zip(self.scene.targets, phasors):

                n_d   = target.delay_sample(cfg)
                phi_d = target.doppler_phase(m, cfg)

                # full received signal for this target this pulse:
                # rx(t) = phasor × doppler_phase × pulse
                # where phasor = alpha × exp(-j4πR/λ)  ← range phase included
                rx[n_d : n_d + cfg.N_samples_pulse] += phasor * phi_d * pulse

            # ── add thermal noise ─────────────────────────────────────────────
            if with_noise:
                noise = noise_std * (
                    np.random.randn(cfg.N_s) + 1j * np.random.randn(cfg.N_s)
                )
                rx += noise

            IQ_matrix[m, :] = rx.astype(np.complex64)

            # progress indicator every 100 pulses
            if (m + 1) % 100 == 0:
                print(f"  pulse {m+1:4d} / {cfg.N_pulse}")

        print(f"[IQGenerator] done. matrix shape: {IQ_matrix.shape}")
        print(f"[IQGenerator] memory           : "
              f"{IQ_matrix.nbytes / 1e6:.1f} MB")

        return IQ_matrix

    def save(self, IQ_matrix: np.ndarray, base_path: str):
        """
        Save IQ matrix as .npy file.
        Sidecar metadata saved separately via MetaData class.
        """
        path = f"{base_path}.npy"
        np.save(path, IQ_matrix)
        print(f"[IQGenerator] saved → {path}")


def main():
    cfg = RADARConfig()

    tx = Transmitter(cfg)

    from Target import Target
    scene = Scene.free_space(
        targets=[
            Target(R=1000, vr=10,  sigma=1.0,  name="drone"),
            Target(R=1000, vr=10,  sigma=1.0, name="drone"),
            Target(R=4000, vr=0,   sigma=5.0,  name="static"),
        ],
        name="free_space_test"
    )

    #scene.validate(cfg)

    gen = IQGenerator(cfg, tx, scene)

    # ── without noise ─────────────────────────────────────────────────────────
    IQ_clean = gen.generate(with_noise=False)
    gen.save(IQ_clean, "iq_free_space_clean")

    # ── with noise ────────────────────────────────────────────────────────────
    IQ_noisy = gen.generate(with_noise=True)
    gen.save(IQ_noisy, "iq_free_space_noisy")


if __name__ == "__main__":
    main()