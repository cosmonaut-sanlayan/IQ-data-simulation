"""
=============================================================================
Submarine Pulse RADAR - IQ Data Simulation
=============================================================================
RADAR Specs:
  - Type           : Pulse RADAR (rectangular pulse, no chirp)
  - Frequency      : 9.9 GHz (center of 9.8–10 GHz band)
  - Max Range      : 5000 m
  - Min Range      : 75 m
  - PRF            : 3030 Hz
  - PRI            : 33.3 µs
  - Pulse Width    : 3 µs
  - Dwell Time     : 38 ms  → ~115 pulses per CPI
  - Azimuth BW     : 15°
  - Elevation BW   : 11° (center of 7–15°)
  - Max target vel : 25 m/s

Simulation produces:
  1. Raw IQ data matrix  [num_pulses × num_range_bins]
  2. Range profile (magnitude of one pulse)
  3. Range-Time (slow time) intensity map
  4. Doppler-Range map (2D FFT)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# =============================================================================
# 1. RADAR PARAMETERS
# =============================================================================

# --- RF ---
fc      = 9.9e9          # Center frequency (Hz)
c       = 3e8            # Speed of light (m/s)
lambda_ = c / fc         # Wavelength (m) ~ 0.0303 m

# --- Timing ---
tau     = 3e-6           # Pulse width (s)
PRF     = 3030           # Pulse Repetition Frequency (Hz)
PRI     = 1 / PRF        # Pulse Repetition Interval (s) ~ 33.0 µs
T_dwell = 38e-3          # Dwell time (s)
N_p     = int(PRF * T_dwell)   # Number of pulses per CPI

# --- Sampling ---
# Rule: fs >= 2 × (1/tau) for rectangular pulse bandwidth
# Pulse BW ~ 1/tau = 333 kHz → use fs = 10 MHz for comfortable oversampling
fs      = 10e6           # Sampling rate (Hz)
dt      = 1 / fs         # Sample spacing (s)

# --- Range ---
R_max   = 5000           # Max range (m)
R_min   = 75             # Min range (m)

# Samples per PRI (full listening window)
N_s = int(PRI * fs)      # samples per pulse repetition interval

# Range bin size
range_res = c / (2 * fs) # metres per sample ~ 15 m

# Range axis
range_axis = np.arange(N_s) * range_res  # (m)

# --- Transmit pulse (baseband rectangular) ---
N_pulse = int(tau * fs)  # number of samples in one pulse

print("=" * 60)
print("RADAR SIMULATION PARAMETERS")
print("=" * 60)
print(f"  Center frequency   : {fc/1e9:.2f} GHz")
print(f"  Wavelength         : {lambda_*100:.2f} cm")
print(f"  Pulse width (tau)  : {tau*1e6:.1f} µs")
print(f"  PRF                : {PRF} Hz")
print(f"  PRI                : {PRI*1e6:.2f} µs")
print(f"  Dwell time         : {T_dwell*1e3:.1f} ms")
print(f"  Pulses per CPI     : {N_p}")
print(f"  Sampling rate      : {fs/1e6:.1f} MHz")
print(f"  Samples per PRI    : {N_s}")
print(f"  Range resolution   : {range_res:.2f} m")
print(f"  Max unambiguous R  : {range_axis[-1]:.1f} m")
print(f"  Pulse samples      : {N_pulse}")
print("=" * 60)


# =============================================================================
# 2. POINT TARGET DEFINITION
# =============================================================================
# Define one point target (e.g., a small UAV / drone)

target = {
    "name"      : "UAV / Drone",
    "range_0"   : 3000.0,    # Initial range (m)
    "velocity"  : 0.0,      # Radial velocity (m/s), positive = moving away
    "rcs"       : 01.0,      # Radar Cross Section (m²) — small drone
}

print(f"\nTARGET: {target['name']}")
print(f"  Initial range : {target['range_0']} m")
print(f"  Velocity      : {target['velocity']} m/s (radial)")
print(f"  RCS           : {target['rcs']} m²")
print(f"  Doppler freq  : {2*target['velocity']/lambda_:.2f} Hz")
print("=" * 60)


# =============================================================================
# 3. RADAR EQUATION — compute target amplitude (signal power)
# =============================================================================

Pt   = 5e3          # Transmit power (W)  — 5 kW typical submarine radar
G    = 10**(30/10)  # Antenna gain (linear) — 30 dB
NF   = 10**(5/10)   # Noise figure (linear) — 5 dB
L    = 10**(4/10)   # System losses (linear) — 4 dB
T0   = 290          # System temperature (K)
k_B  = 1.38e-23     # Boltzmann constant
B    = 1 / tau      # Noise bandwidth ≈ pulse bandwidth (Hz)

R0   = target["range_0"]
sigma = target["rcs"]

# Received power (Radar equation)
Pr = (Pt * G**2 * lambda_**2 * sigma) / \
     ((4 * np.pi)**3 * R0**4 * L)

# Noise power
Pn = k_B * T0 * B * NF

SNR_linear = Pr / Pn
SNR_dB     = 10 * np.log10(SNR_linear)

print(f"\nRADAR EQUATION")
print(f"  Received power     : {Pr:.3e} W")
print(f"  Noise power        : {Pn:.3e} W")
print(f"  SNR at {R0/1e3:.1f} km    : {SNR_dB:.1f} dB")
print("=" * 60)

# Target complex amplitude (voltage ~ sqrt(power))
A_target = np.sqrt(Pr)


# =============================================================================
# 4. GENERATE IQ DATA MATRIX  [N_p × N_s]
# =============================================================================
# Fast time  = columns (range bins, within one PRI)
# Slow time  = rows    (pulse index, across CPI)

np.random.seed(42)  # reproducibility

# Pre-allocate IQ matrix (complex)
IQ = np.zeros((N_p, N_s), dtype=complex)

for pulse_idx in range(N_p):

    t_pulse = pulse_idx * PRI          # absolute time of this pulse (s)

    # --- Target range at this pulse (changes with velocity) ---
    R_t = target["range_0"] + target["velocity"] * t_pulse

    # --- Time delay to target (two-way) ---
    tau_delay = 2 * R_t / c            # seconds

    # --- Range bin index of target ---
    bin_delay = int(tau_delay * fs)    # sample index

    # --- Doppler phase shift (accumulated across pulses) ---
    # Phase of returned signal: phi = -4π R / λ
    phi_doppler = -4 * np.pi * R_t / lambda_

    # --- Build the received pulse in fast time ---
    # The echo is a delayed copy of the transmitted rectangular pulse
    # with Doppler phase applied

    pulse_end = bin_delay + N_pulse

    if bin_delay >= 0 and pulse_end <= N_s:
        # Rectangular pulse echo (baseband IQ)
        IQ[pulse_idx, bin_delay:pulse_end] += A_target * np.exp(1j * phi_doppler)

    # --- Add complex AWGN noise ---
    noise_std = np.sqrt(Pn / 2)       # per I and Q channel
    noise = noise_std * (
        np.random.randn(N_s) + 1j * np.random.randn(N_s)
    )
    IQ[pulse_idx, :] += noise

print(f"\nIQ data matrix generated: {IQ.shape}  [pulses × range bins]")
print(f"  Data type  : {IQ.dtype}")
print(f"  Memory     : {IQ.nbytes / 1024:.1f} KB")


# =============================================================================
# 5. PLOTS
# =============================================================================

fig = plt.figure(figsize=(16, 14))
fig.patch.set_facecolor('#0d1117')
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

GRID   = '#1c2333'
TEXT   = '#e0e6f0'
ACCENT = '#00d4ff'
WARN   = '#ff6b6b'
GREEN  = '#39ff14'

plt.rcParams.update({
    'text.color'       : TEXT,
    'axes.labelcolor'  : TEXT,
    'xtick.color'      : TEXT,
    'ytick.color'      : TEXT,
    'axes.facecolor'   : GRID,
    'axes.edgecolor'   : '#2a3550',
    'grid.color'       : '#1a2540',
    'grid.alpha'       : 0.6,
    'font.family'      : 'monospace',
})

def style_ax(ax, title):
    ax.set_title(title, color=ACCENT, fontsize=11, pad=8)
    ax.grid(True, linestyle='--', linewidth=0.5)
    ax.set_facecolor(GRID)

# ── Plot 1: I channel of pulse 0 (fast time) ──────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(range_axis[:2000], IQ[0, :2000].real, color=ACCENT, linewidth=0.8, label='I (real)')
# Mark target region
t_bin = int((2 * target["range_0"] / c) * fs)
ax1.axvspan(range_axis[t_bin], range_axis[min(t_bin + N_pulse, 1999)],
            color=WARN, alpha=0.25, label='Target echo')
ax1.set_xlabel('Range (m)')
ax1.set_ylabel('Amplitude')
style_ax(ax1, 'I-Channel — Pulse #0 (Fast Time)')
ax1.legend(fontsize=8, facecolor=GRID, edgecolor='#2a3550')

# ── Plot 2: Q channel of pulse 0 ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(range_axis[:2000], IQ[0, :2000].imag, color=GREEN, linewidth=0.8, label='Q (imag)')
ax2.axvspan(range_axis[t_bin], range_axis[min(t_bin + N_pulse, 1999)],
            color=WARN, alpha=0.25, label='Target echo')
ax2.set_xlabel('Range (m)')
ax2.set_ylabel('Amplitude')
style_ax(ax2, 'Q-Channel — Pulse #0 (Fast Time)')
ax2.legend(fontsize=8, facecolor=GRID, edgecolor='#2a3550')

# ── Plot 3: Range profile (magnitude) — single pulse ─────────────────────
ax3 = fig.add_subplot(gs[1, 0])
mag_pulse0 = 20 * np.log10(np.abs(IQ[0, :]) + 1e-20)
ax3.plot(range_axis, mag_pulse0, color=ACCENT, linewidth=0.7)
ax3.axvline(target["range_0"], color=WARN, linestyle='--', linewidth=1.2,
            label=f'Target @ {target["range_0"]/1e3:.1f} km')
ax3.set_xlabel('Range (m)')
ax3.set_ylabel('Magnitude (dBW)')
ax3.set_xlim([0, R_max])
style_ax(ax3, 'Range Profile — Single Pulse (Magnitude dB)')
ax3.legend(fontsize=8, facecolor=GRID, edgecolor='#2a3550')

# ── Plot 4: IQ constellation (scatter) ────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
# Show noise samples and target samples separately
noise_samples = np.concatenate([IQ[i, :t_bin] for i in range(20)])
echo_samples  = np.concatenate([IQ[i, t_bin:t_bin+N_pulse] for i in range(20)])
ax4.scatter(noise_samples.real, noise_samples.imag,
            s=0.5, color='#3a4a6a', alpha=0.4, label='Noise')
ax4.scatter(echo_samples.real, echo_samples.imag,
            s=8, color=WARN, alpha=0.8, label='Target echo')
ax4.set_xlabel('I (real)')
ax4.set_ylabel('Q (imag)')
ax4.set_aspect('equal')
style_ax(ax4, 'IQ Constellation (20 pulses)')
ax4.legend(fontsize=8, facecolor=GRID, edgecolor='#2a3550')

# ── Plot 5: Range-Time (slow time) intensity map ──────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
# Show up to 5 km, all pulses
mag_matrix = 20 * np.log10(np.abs(IQ) + 1e-20)   # [N_p × N_s]
max_bin    = int(R_max / range_res)
im5 = ax5.imshow(
    mag_matrix[:, :max_bin],
    aspect='auto',
    origin='lower',
    extent=[0, R_max, 0, N_p],
    cmap='inferno',
    vmin=np.percentile(mag_matrix, 10),
    vmax=np.percentile(mag_matrix, 99.5),
)
ax5.set_xlabel('Range (m)')
ax5.set_ylabel('Pulse index (slow time)')
style_ax(ax5, 'Range–Slow Time Map (dB Magnitude)')
cb5 = fig.colorbar(im5, ax=ax5, fraction=0.03, pad=0.04)
cb5.ax.yaxis.set_tick_params(color=TEXT)
cb5.set_label('dBW', color=TEXT)

# ── Plot 6: Doppler–Range map (2D FFT across slow time) ───────────────────
ax6 = fig.add_subplot(gs[2, 1])

# Apply Hann window across slow time (axis=0) to suppress sidelobes
window     = np.hanning(N_p).reshape(-1, 1)
IQ_w       = IQ[:, :max_bin] * window

# 2D FFT: slow-time FFT for Doppler
RD_map     = np.fft.fftshift(np.fft.fft(IQ_w, axis=0), axes=0)
RD_dB      = 20 * np.log10(np.abs(RD_map) + 1e-20)

# Doppler axis (Hz)
doppler_axis = np.fft.fftshift(np.fft.fftfreq(N_p, d=PRI))

# Convert Doppler to radial velocity: v = f_d * lambda / 2
vel_axis   = doppler_axis * lambda_ / 2

im6 = ax6.imshow(
    RD_dB,
    aspect='auto',
    origin='lower',
    extent=[0, R_max, vel_axis[0], vel_axis[-1]],
    cmap='plasma',
    vmin=np.percentile(RD_dB, 20),
    vmax=np.percentile(RD_dB, 99.9),
)
ax6.set_xlabel('Range (m)')
ax6.set_ylabel('Radial velocity (m/s)')
ax6.axhline(target["velocity"], color=WARN, linestyle='--',
            linewidth=1.0, label=f'v = {target["velocity"]} m/s')
style_ax(ax6, 'Range–Doppler Map (2D FFT)')
ax6.legend(fontsize=8, facecolor=GRID, edgecolor='#2a3550')
cb6 = fig.colorbar(im6, ax=ax6, fraction=0.03, pad=0.04)
cb6.ax.yaxis.set_tick_params(color=TEXT)
cb6.set_label('dBW', color=TEXT)

# ── Super title ────────────────────────────────────────────────────────────
fig.suptitle(
    f'Submarine Pulse RADAR Simulation  |  fc={fc/1e9:.1f} GHz  '
    f'PRF={PRF} Hz  τ={tau*1e6:.0f}µs  CPI={N_p} pulses',
    fontsize=13, color=ACCENT, y=0.98
)
'''
plt.savefig('/mnt/user-data/outputs/radar_iq_simulation.png',
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())'''
plt.show()
print("\nPlot saved  radar_iq_simulation.png")

'''
# =============================================================================
# 6. SAVE RAW IQ DATA  (numpy .npz)
# =============================================================================
np.savez(
    '/mnt/user-data/outputs/radar_iq_data.npz',
    IQ          = IQ,
    range_axis  = range_axis,
    fs          = fs,
    PRF         = PRF,
    PRI         = PRI,
    fc          = fc,
    lambda_     = lambda_,
    tau         = tau,
    N_p         = N_p,
    N_s         = N_s,
    range_res   = range_res,
    target_range= target["range_0"],
    target_vel  = target["velocity"],
    target_rcs  = target["rcs"],
    SNR_dB      = SNR_dB,
)
print("IQ data saved  → radar_iq_data.npz")
print("\nDone. ✅")
'''