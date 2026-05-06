import numpy as np
from dataclasses import dataclass, field
from constants import *

@dataclass 
class RADARConfig:
    # RADAR parameters
    type: str = "LFM Pulse RADAR"
    range_min : float = 75.0                      # Minimum range in meters
    range_max : float = 5000.0                    # Maximum range in meters
    frequency_min : float = 9.8e9                 # Minimum frequency in Hz
    frequency_max : float = 10e9                  # Maximum frequency in Hz
    velocity_max : float = 25.0                   # Maximum velocity in m/s
    fs : int = 400e6                            # Sampling frequency in Hz
    pulse_width : float = 0.4e-6                  # Pulse width in seconds
    fc : float = 9.9e9                            # Carrier frequency in Hz
    dwell_time : float = 388e-3                   # Dwell time in seconds
    azimuth_beamwidth : float = 7.0               # Azimuth beamwidth in degrees
    elevation_beamwidth: float = 15.0             # Elevation beamwidth in degrees
    elevation_angle: float = 30.0                 # Elevation angle in degrees
    azimuth_angle: float = 110.0                  # Azimuth angle in degrees

    # Transmitter parameters
    PT: float = 12.9                              # Transmitted power in Watts
    GT: float = 21.6                              # Transmitter gain in dBi
    GR: float = 21.6                              # Receiver gain in dBi
    system_loss: float = 6.0                      # System loss in dB
    range_accuracy : float = 0.2                  # Range accuracy in meters
    noise_figure:float = 4.5                      # Noise figure in dB

    # Receiver parameters
    N_pulse: int = 1024                           # Number of pulses
    
    # Derived parameters
    wavelength: float = field(init=False)         # Wavelength in meters
    PRI: float = field(init=False)                # pulse repetition interval, seconds
    PRF: float = field(init=False)                # pulse repetition frequency, Hz
    N_s: int   = field(init=False)                # samples per PRI
    k: float   = field(init=False)                # LFM chirp rate, Hz/s
    B: float = field(init=False)                  # Bandwidth in Hz
    range_res: float = field(init=False)          # Range resolution in meters
    noise_power: float = field(init=False)        # Noise power in Watts
    TBP: float = field(init=False)                # time-bandwidth product
    CPI_duration:   float = field(init=False)     # total CPI time, seconds
    velocity_res:   float = field(init=False)     # Doppler velocity resolution, m/s
    velocity_unamb: float = field(init=False)     # max unambiguous velocity, m/s
    N_samples_pulse: int = field(init=False)      # Number of samples per pulse


    def __post_init__(self):
        
        self.B = self.frequency_max - self.frequency_min
        self.wavelength = c / self.fc
        self.PRI = (2 * self.range_max) / c
        self.PRF = 1/self.PRI
        self.N_s = int(round(self.PRI * self.fs))
        self.k = self.B / self.pulse_width
        self.range_res = c / (2 * self.B)
        #self.noise_power = k_B * T_0 * self.noise_figure_linear * self.B
        self.TBP = self.B * self.pulse_width  
        self.CPI_duration   = self.N_pulse * self.PRI
        self.velocity_res   = self.wavelength / (2 * self.CPI_duration)
        self.velocity_unamb = self.wavelength / (4 * self.PRI)
        self.N_samples_pulse = int(round(self.pulse_width * self.fs))

        assert self.fs >= 2 * self.B,                   "Nyquist violated: fs must be >= 2*B"
        assert self.pulse_width < self.PRI,             "pulse width must be less than PRI"
        assert self.range_min > 0,                      "range_min must be positive"
        assert self.range_max > self.range_min,         "range_max must exceed range_min"
        assert self.frequency_max > self.frequency_min, "frequency_max must exceed frequency_min"
 

    
    def summary(self):
        print(f"RADAR Type: {self.type}")
        print(f"Range: {self.range_min} m to {self.range_max} m")
        print(f"Frequency: {self.frequency_min/1e9} GHz to {self.frequency_max/1e9} GHz")
        print(f"Velocity: up to {self.velocity_max} m/s")
        print(f"Sampling Frequency: {self.fs/1e6} MHz")
        print(f"Pulse Width: {self.pulse_width*1e6} microseconds")
        print(f"Carrier Frequency: {self.fc/1e9} GHz")
        print(f"Dwell Time: {self.dwell_time*1e3} ms")
        print(f"Azimuth Beamwidth: {self.azimuth_beamwidth} degrees")
        print(f"Elevation Beamwidth: {self.elevation_beamwidth} degrees")
        print(f"Transmitted Power: {self.PT} W")
        print(f"Transmitter Gain: {self.GT} dBi")
        print(f"Receiver Gain: {self.GR} dBi")
        print(f"System Loss: {self.system_loss} dB")
        print(f"Bandwidth: {self.B/1e6} MHz")
        print(f"Wavelength: {self.wavelength:.3e} m")
        print(f"Pulse Repetition Interval (PRI): {self.PRI*1e3:.3f} ms")
        print(f"Pulse Repetition Frequency (PRF): {self.PRF:.3f} Hz")
        print(f"Range Resolution: {self.range_res:.3f} meters")
        print(f"Number of Samples per PRI: {self.N_s}")
        print(f"LFM Chirp Rate: {self.k:.3f} Hz/s")
        #print(f"Noise Power: {self.noise_power:.3e} W")
        print(f"Time-Bandwidth Product: {self.TBP:.3f}")
        print(f"CPI Duration: {self.CPI_duration:.3f} seconds")
        print(f"Velocity Resolution: {self.velocity_res:.3f} m/s")
        print(f"Max Unambiguous Velocity: {self.velocity_unamb:.3f} m/s")
        print(f"Range Accuracy: {self.range_accuracy:.3f} meters")
        print(f"Noise Figure: {self.noise_figure} dB")
        print(f"Number of Pulses (CPI)  : {self.N_pulse}")
        print(f"Samples per Pulse       : {self.N_samples_pulse}")
    
    def db_to_linear(self, db_value):
        return 10 ** (db_value / 10)

def main():
    radar_config = RADARConfig()
    radar_config.summary()

if __name__ == "__main__":
    main()