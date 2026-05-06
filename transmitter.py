import numpy as np 
import matplotlib.pyplot as plt
from RADAR_config import RADARConfig

class Transmitter:
    def __init__(self, cfg):
        self.cfg = cfg
        
    def generate_waveform(self):
        t = np.arange(self.cfg.N_samples_pulse) / self.cfg.fs - self.cfg.pulse_width / 2
        pulse = np.exp(1j * np.pi * self.cfg.k * t**2)

        return pulse
    
    def plot_waveform(self):
        pulse = self.generate_waveform()
        t = np.arange(self.cfg.N_samples_pulse) / self.cfg.fs - self.cfg.pulse_width / 2

        fig, axes = plt.subplots(figsize=(10, 5))

        axes.plot(t * 1e6, pulse.real, label='Real')
        axes.plot(t * 1e6, pulse.imag, label='Imag', alpha=0.8)
        axes.set_xlabel('Time (µs)')
        axes.set_ylabel('Amplitude')
        axes.set_title('LFM Chirp — I and Q')
        axes.legend()
        axes.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

def main():
    cfg = RADARConfig()
    tx = Transmitter(cfg)
    tx.plot_waveform()

if __name__ == "__main__":
    main()