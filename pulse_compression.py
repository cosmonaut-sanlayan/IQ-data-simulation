import numpy as np
from RADAR_config import RADARConfig
from constants import c
from transmitter import Transmitter


class PulseCompressor:
    """
    Matched-filter based pulse compression for the generated IQ matrix.

    Input shape:  [N_pulse, N_s]
    Output shape: [N_pulse, N_s]
    """

    def __init__(self, cfg: RADARConfig, transmitter: Transmitter):
        self.cfg = cfg
        self.transmitter = transmitter
        self.reference = self.transmitter.generate_waveform().astype(np.complex64)
        self.hamming = np.hamming(len(self.reference)).astype(np.float32)
        self.windowed_reference = self.reference * self.hamming
        self.broadening_factor = float(
            len(self.reference) * np.sum(self.hamming ** 2) / (np.sum(self.hamming) ** 2))
        
    def compress(self, iq_matrix: np.ndarray) -> np.ndarray:
        """
        Apply FFT-domain matched filtering independently to every pulse.
        """
        if iq_matrix.ndim != 2:
            raise ValueError("iq_matrix must be a 2D array with shape [N_pulse, N_s]")
        if len(self.reference) > iq_matrix.shape[1]:
            raise ValueError("chirp length cannot exceed the number of range bins")

        tx_pulse = np.zeros(iq_matrix.shape[1], dtype=np.complex64)
        tx_pulse[: len(self.windowed_reference)] = self.windowed_reference

        tx_conj = np.conjugate(np.fft.fft(tx_pulse))
        rx_fft = np.fft.fft(iq_matrix, axis=1)
        rx_mul = rx_fft * tx_conj[None, :]
        compressed = np.fft.ifft(rx_mul, axis=1).astype(np.complex64)

        return compressed

    def get_broadening_factor(self) -> float:
        return self.broadening_factor

    def range_axis(self) -> np.ndarray:
        return np.arange(self.cfg.N_s) * c / (2 * self.cfg.fs)
