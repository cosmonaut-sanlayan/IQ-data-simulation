from RADAR_config import RADARConfig
import numpy as np
from constants import *

class Target:

    def __init__(self, R: float, vr:float, sigma:float, name:str = "Target"):
        self.name = name
        self.R = R
        self.vr = vr
        self.sigma = sigma
    
    def delay_sample(self, cfg: RADARConfig) -> int:
        """
        Round-trip delay → sample index.
        n_d = round(2R / c × fs)
        """
        return int(round(2 * self.R / c * cfg.fs))

    def echo_phasor(self, cfg: RADARConfig) -> complex:
        """
        Full complex echo amplitude.

        Combines two things:
          1. magnitude  →  from radar range equation  sqrt(Pr)
          2. range phase → exp(-j4πR/λ)  phase from two-way propagation

        Returns
        -------
        complex scalar α × exp(-j4πR/λ)
        Used in IQ loop as:
            rx[n_d : n_d + N_samples_pulse] += echo_phasor × doppler_phase × pulse
        """
        # ── magnitude from radar equation ──────────────────────────
        numerator   = (cfg.PT
                       * cfg.GT_linear
                       * cfg.GR_linear
                       * cfg.wavelength**2
                       * self.sigma)

        denominator = ((4 * np.pi)**3
                       * self.R**4
                       * cfg.system_loss_linear)

        Pr    = numerator / denominator        # received power, Watts
        alpha = np.sqrt(Pr)                    # voltage amplitude, real

        # ── range phase — two-way propagation ──────────────────────
        phi_range = np.exp(-1j * 4 * np.pi * self.R / cfg.wavelength)

        return alpha * phi_range               # complex scalar

    def doppler_phase(self, m: int, cfg: RADARConfig) -> complex:
        """
        Slow-time phase rotation for pulse index m.

        φ(m) = exp(j × 4π × vr × m × PRI / λ)

        Positive vr (approaching) → positive Doppler frequency.
        This is what the Doppler FFT resolves across M pulses.
        """
        return np.exp(1j * 4 * np.pi * self.vr * m * cfg.PRI / cfg.wavelength)
    
    def validate(self, cfg: RADARConfig):
        """Check target is physically consistent with radar config."""
        assert self.R >= cfg.range_min, \
            f"{self.name}: R={self.R}m below range_min={cfg.range_min}m"
        assert self.R <= cfg.range_max, \
            f"{self.name}: R={self.R}m exceeds range_max={cfg.range_max}m"
        assert abs(self.vr) <= cfg.velocity_max, \
            f"{self.name}: vr={self.vr}m/s exceeds velocity_max={cfg.velocity_max}m/s"
        assert self.sigma > 0, \
            f"{self.name}: sigma must be positive"

        n_d = self.delay_sample(cfg)
        assert n_d + cfg.N_samples_pulse <= cfg.N_s, \
            f"{self.name}: echo clips PRI buffer " \
            f"(n_d={n_d} + N_samples_pulse={cfg.N_samples_pulse} > N_s={cfg.N_s})"

        phasor   = self.echo_phasor(cfg)
        alpha    = abs(phasor)
        f_d      = 2 * self.vr / cfg.wavelength

        print(f"[{self.name}] validated OK")
        print(f"  range         = {self.R} m")
        print(f"  velocity      = {self.vr} m/s")
        print(f"  RCS           = {self.sigma} m²  ({10*np.log10(self.sigma):.1f} dBsm)")
        print(f"  delay sample  = {n_d}  ({n_d * c / (2*cfg.fs):.2f} m)")
        print(f"  amplitude     = {alpha:.4e} V")
        print(f"  range phase   = {np.angle(phasor):.4f} rad")
        print(f"  Doppler freq  = {f_d:.2f} Hz")
        print(f"  Doppler bin   = {f_d * cfg.N_pulse * cfg.PRI:.2f}")

        raw_phase = -4 * np.pi * self.R / cfg.wavelength
        print(f"  raw range phase (unwrapped) = {raw_phase:.2f} rad")
        print(f"  range phase (wrapped)       = {np.angle(phasor):.4f} rad")
        print(f"  wavelength                  = {cfg.wavelength:.4e} m")


def main():
    cfg = RADARConfig()

    t1 = Target(R=1000, vr=10,  sigma=1.0,  name="drone")
    t2 = Target(R=2500, vr=-5,  sigma=10.0, name="vehicle")
    t3 = Target(R=4000, vr=0,   sigma=0.1,  name="static")

    for t in [t1, t2, t3]:
        t.validate(cfg)
        print()

if __name__ == "__main__":
    main()  