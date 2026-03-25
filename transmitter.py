# transmitter.py
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field

# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
C = 3e8  # speed of light, m/s


# ─────────────────────────────────────────────
#  RadarConfig  — pure data, no logic
# ─────────────────────────────────────────────
@dataclass
class RadarConfig:
    # Carrier
    f_c: float = 10e9          # Hz  (10 GHz X-band)

    # Waveform timing
    tau: float = 20e-6         # pulse width, seconds (20 µs)
    B: float = 2e6             # chirp bandwidth, Hz (2 MHz)
    PRI: float = 1e-3          # pulse repetition interval, s (1 ms)

    # Sampling
    f_s: float = 5e6           # sampling rate, Hz — must be >= 2*B

    # System (for radar equation later)
    P_t: float = 1e4           # peak tx power, W (10 kW)
    G_t: float = 30.0          # tx antenna gain, dBi
    G_r: float = 30.0          # rx antenna gain, dBi
    F: float = 3.0             # noise figure, dB
    T_0: float = 290.0         # noise temperature, K

    # Derived — computed after init
    lam: float = field(init=False)       # wavelength, m
    PRF: float = field(init=False)       # pulse repetition frequency, Hz
    N_s: int   = field(init=False)       # samples per PRI
    N_pulse: int = field(init=False)     # samples within the pulse
    k: float   = field(init=False)       # LFM chirp rate, Hz/s
    TBP: float = field(init=False)       # time-bandwidth product

    def __post_init__(self):
        assert self.f_s >= 2 * self.B, "f_s must satisfy Nyquist: f_s >= 2*B"
        assert self.tau < self.PRI,    "pulse width must be less than PRI"

        self.lam     = C / self.f_c
        self.PRF     = 1.0 / self.PRI
        self.N_s     = int(round(self.PRI * self.f_s))
        self.N_pulse = int(round(self.tau * self.f_s))
        self.k       = self.B / self.tau   # chirp rate Hz/s
        self.TBP     = self.B * self.tau

    def summary(self):
        print("=" * 48)
        print("  RadarConfig")
        print("=" * 48)
        print(f"  f_c         = {self.f_c/1e9:.2f} GHz")
        print(f"  lambda      = {self.lam*100:.2f} cm")
        print(f"  tau         = {self.tau*1e6:.1f} µs")
        print(f"  B           = {self.B/1e6:.1f} MHz")
        print(f"  TBP         = {self.TBP:.1f}  (B × tau)")
        print(f"  PRF         = {self.PRF:.0f} Hz")
        print(f"  PRI         = {self.PRI*1e3:.2f} ms")
        print(f"  f_s         = {self.f_s/1e6:.1f} MHz")
        print(f"  N_s         = {self.N_s}  samples/PRI")
        print(f"  N_pulse     = {self.N_pulse}  samples/pulse")
        print(f"  range res   = {C/(2*self.B):.1f} m  (after compression)")
        print(f"  max range   = {C*self.PRI/2/1e3:.1f} km  (unambiguous)")
        print("=" * 48)


# ─────────────────────────────────────────────
#  Waveform  — generates complex baseband pulse
# ─────────────────────────────────────────────
class Waveform:
    """
    Generates a complex baseband transmitted pulse.

    simple pulse:  s(t) = rect(t/tau)
    LFM chirp:     s(t) = rect(t/tau) * exp(j * pi * k * t^2)
    """

    def __init__(self, cfg: RadarConfig, kind: str = "lfm"):
        assert kind in ("simple", "lfm"), "kind must be 'simple' or 'lfm'"
        self.cfg  = cfg
        self.kind = kind

        # time axis centred on zero for the pulse duration
        self._t = np.arange(cfg.N_pulse) / cfg.f_s - cfg.tau / 2

    # ── core pulse ───────────────────────────
    def generate(self) -> np.ndarray:
        """
        Returns complex baseband pulse, length N_pulse, unit amplitude.
        Caller inserts this into a full PRI buffer at the desired position.
        """
        t = self._t
        if self.kind == "simple":
            pulse = np.ones(len(t), dtype=complex)
        else:  # lfm
            pulse = np.exp(1j * np.pi * self.cfg.k * t**2)

        return pulse  # shape: (N_pulse,)

    def full_pri_buffer(self) -> np.ndarray:
        """
        Returns a zero-padded PRI-length buffer with pulse at the start.
        Shape: (N_s,)  — matches one row of the IQ matrix.
        """
        buf = np.zeros(self.cfg.N_s, dtype=complex)
        pulse = self.generate()
        buf[: self.cfg.N_pulse] = pulse
        return buf

    # ── matched filter ───────────────────────
    def get_matched_filter(self) -> np.ndarray:
        """
        Matched filter = conjugate time-reverse of the pulse.
        For LFM: this is exp(-j * pi * k * t^2), same length as pulse.
        Used for pulse compression (convolution in range processing).
        """
        pulse = self.generate()
        return np.conj(pulse[::-1])   # time-reverse + conjugate

    # ── diagnostics ─────────────────────────
    def instantaneous_frequency(self) -> np.ndarray:
        """
        Numerical derivative of unwrapped phase → inst. freq in Hz.
        Should be linear from -B/2 to +B/2 for LFM.
        """
        pulse = self.generate()
        phase = np.unwrap(np.angle(pulse))
        f_inst = np.diff(phase) / (2 * np.pi) * self.cfg.f_s
        return f_inst


# ─────────────────────────────────────────────
#  Validation plots
# ─────────────────────────────────────────────
def validate_transmitter(cfg: RadarConfig, wf: Waveform):
    pulse = wf.generate()
    t_us  = wf._t * 1e6          # µs for plotting

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"Transmitter validation — {wf.kind.upper()}  "
        f"(tau={cfg.tau*1e6:.0f}µs, B={cfg.B/1e6:.1f}MHz, TBP={cfg.TBP:.0f})",
        fontsize=13
    )

    # ── Check 1: I/Q time domain ─────────────
    ax = axes[0, 0]
    ax.plot(t_us, pulse.real, label="I (real)", lw=1.2)
    ax.plot(t_us, pulse.imag, label="Q (imag)", lw=1.2, alpha=0.8)
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Check 1 — I/Q time domain")
    ax.legend(fontsize=9)
    ax.axvline(-cfg.tau/2*1e6, color="gray", ls="--", lw=0.8, label="pulse edges")
    ax.axvline( cfg.tau/2*1e6, color="gray", ls="--", lw=0.8)
    ax.grid(True, alpha=0.3)

    # ── Check 2: instantaneous frequency ────
    ax = axes[0, 1]
    f_inst = wf.instantaneous_frequency()
    t_mid  = (t_us[:-1] + t_us[1:]) / 2
    ax.plot(t_mid, f_inst / 1e3, lw=1.5, color="C2")
    ax.axhline(-cfg.B/2/1e3, color="gray", ls="--", lw=0.8)
    ax.axhline( cfg.B/2/1e3, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Inst. frequency (kHz)")
    ax.set_title("Check 2 — instantaneous frequency (should be linear)")
    ax.grid(True, alpha=0.3)

    # ── Check 3: power spectrum ──────────────
    ax = axes[1, 0]
    NFFT   = 4 * len(pulse)           # zero-pad for smoother spectrum
    spec   = np.fft.fftshift(np.fft.fft(pulse, n=NFFT))
    freqs  = np.fft.fftshift(np.fft.fftfreq(NFFT, d=1/cfg.f_s))
    power  = 20 * np.log10(np.abs(spec) + 1e-12)
    power -= power.max()              # normalise to 0 dB peak
    ax.plot(freqs / 1e3, power, lw=1.2, color="C3")
    ax.axvline(-cfg.B/2/1e3, color="gray", ls="--", lw=0.8, label="±B/2")
    ax.axvline( cfg.B/2/1e3, color="gray", ls="--", lw=0.8)
    ax.set_xlim(-cfg.B*2/1e3, cfg.B*2/1e3)
    ax.set_ylim(-60, 5)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Normalised power (dB)")
    ax.set_title("Check 3 — spectrum (should be ~rect, width = B)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Check 4: autocorrelation (pulse compression preview) ────
    ax = axes[1, 1]
    mf      = wf.get_matched_filter()
    corr    = np.convolve(pulse, mf, mode="full")
    corr_db = 20 * np.log10(np.abs(corr) + 1e-12)
    corr_db -= corr_db.max()
    # time axis in µs, centred
    t_corr  = (np.arange(len(corr)) - len(corr)//2) / cfg.f_s * 1e6
    ax.plot(t_corr, corr_db, lw=1.2, color="C4")
    ax.axhline(-13.2, color="gray", ls="--", lw=0.8, label="-13.2 dB (first null)")
    # expected compressed width 1/B in µs
    expected_width = 1/cfg.B * 1e6
    ax.axvline(-expected_width/2, color="red", ls=":", lw=0.8, label=f"1/B = {expected_width:.2f}µs")
    ax.axvline( expected_width/2, color="red", ls=":", lw=0.8)
    ax.set_xlim(-8*expected_width, 8*expected_width)
    ax.set_ylim(-60, 5)
    ax.set_xlabel("Delay (µs)")
    ax.set_ylabel("Normalised power (dB)")
    ax.set_title("Check 4 — autocorrelation / pulse compression")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("transmitter_validation.png", dpi=150)
    print("\n[saved] transmitter_validation.png")
    plt.show()

    # ── Print numeric checks ─────────────────
    print("\n── Numeric checks ──────────────────────")
    # 3dB bandwidth of spectrum
    mask  = power > -3
    bw_3db = (freqs[mask].max() - freqs[mask].min()) / 1e3
    print(f"  Spectrum 3dB BW : {bw_3db:.1f} kHz  (expected {cfg.B/1e3:.0f} kHz)")

    # compressed pulse width at -13.2 dB (first null of sinc)
    peak_idx = np.argmax(np.abs(corr))
    mask_corr = corr_db > -13.2
    width_samples = np.sum(mask_corr)
    width_us = width_samples / cfg.f_s * 1e6
    print(f"  Compressed width: {width_us:.3f} µs  (expected {1/cfg.B*1e6:.3f} µs)")
    print(f"  TBP check       : {cfg.TBP:.1f}  =  tau/compressed_width = "
          f"{cfg.tau*1e6/width_us:.1f}")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    cfg = RadarConfig(
        f_c   = 10e9,    # 10 GHz
        tau   = 20e-6,   # 20 µs pulse
        B     = 2e6,     # 2 MHz chirp bandwidth
        PRI   = 1e-3,    # 1 ms PRI
        f_s   = 5e6,     # 5 MHz sample rate  (2.5× oversampled)
    )
    cfg.summary()

    wf = Waveform(cfg, kind="lfm")
    validate_transmitter(cfg, wf)