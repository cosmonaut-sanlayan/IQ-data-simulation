import matplotlib.pyplot as plt
import numpy as np
from RADAR_config import RADARConfig
from constants import c

cfg = RADARConfig()

IQ_clean= np.load(r"iq_free_space_clean.npy")
IQ_noisy = np.load(r"iq_free_space_noisy.npy")

IQ_mag = np.abs(IQ_noisy)
range_axis = np.arange(cfg.N_s) * c / (2 * cfg.fs)

plt.figure(figsize=(10, 5))
plt.imshow(
    IQ_mag,
    aspect='auto',
    origin='lower',
    cmap='viridis',
    extent=[range_axis[0], range_axis[-1], 0, IQ_mag.shape[0] - 1],
)
plt.xlabel("Range (m)")
plt.ylabel("Pulse Number")
plt.title("IQ Magnitude")
plt.colorbar(label="Magnitude")
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(3, 1, figsize=(12, 10))

row_clean = IQ_clean[0, :]
row_noisy = IQ_noisy[0, :]

# magnitude
axes[0].plot(range_axis, np.abs(row_clean), lw=0.8)
axes[0].set_title("clean - magnitude of first pulse")
axes[0].set_xlabel("Range (m)")
axes[0].set_ylabel("|rx|")
axes[0].grid(True, alpha=0.3)

axes[1].plot(range_axis, np.abs(row_noisy), lw=0.5, alpha=0.7)
axes[1].set_title("noisy - magnitude of first pulse")
axes[1].set_xlabel("Range (m)")
axes[1].set_ylabel("|rx|")
axes[1].grid(True, alpha=0.3)

# overlay to confirm target is there underneath
axes[2].plot(range_axis, np.abs(row_noisy), lw=0.5, alpha=0.6, label="noisy")
axes[2].plot(range_axis, np.abs(row_clean) * 500, lw=1.2, label="clean x 500 (scaled up)")
axes[2].set_title("overlay - clean scaled up to show target positions")
axes[2].set_xlabel("Range (m)")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
