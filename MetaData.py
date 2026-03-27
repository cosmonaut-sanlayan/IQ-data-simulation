from dataclasses import dataclass, field
from RADAR_config import RADARConfig
from constants import *

@dataclass
class MetaData:

    #RADAR PARAMETERS
    radarID : int = field(default=1)                  # Unique identifier for the radar system
    panelID : int = field(default=1)                  # Identifier for the radar panel
    operationMode : int = field(default=0)            # Operation mode of the radar
    radarFreq: float = field(default=0.0)             # Radar frequency in Hz
    wavelength: float = field(default=0.0)            # Wavelength in meters
    bandwidth: float = field(default=0.0)             # Bandwidth in Hz
    pulseWidth: float = field(default=0.0)            # Pulse width in seconds
    PRF: float = field(default=0.0)                   # Pulse repetition frequency in Hz
    PRI: float = field(default=0.0)                   # Pulse repetition interval in seconds
    transmissionPower: float = field(default=0.0)     # Transmitted power in Watts
    GT: float = field(default=0.0)                    # Transmitter gain in linear scale
    GR: float = field(default=0.0)                    # Receiver gain in linear scale
    system_loss: float = field(default=0.0)           # System loss in linear scale
    noise_figure: float = field(default=0.0)          # Noise figure in linear scale
    noiseTemp: float = field(default=0.0)             # Noise temperature in Kelvin

    #WAVEFORM PARAMETERS
    waveformID: int = field(default=0)                # Identifier for the waveform
    waveformType: int = field(default=0)              # Type of the waveform
    samplingFrequency: float = field(default=0.0)     # Sampling frequency in Hz
    adcBits: int = field(default=0)                   # Number of bits for ADC
    N_samples_pulse: int = field(default=0)           # Number of samples per pulse
    N_pulse: int = field(default=0)                   # Number of pulses in the coherent processing interval (CPI)
    dwellID: int = field(default=1)                   # Identifier for the dwell
    dwell_time: float = field(default=0.0)            # Dwell time in seconds

    #RANGE AND TIMING PARAMETERS
    range_min: float = field(default=0.0)             # Minimum range in meters
    range_max: float = field(default=0.0)             # Maximum range in meters
    range_res: float = field(default=0.0)             # Range resolution in meters
    range_bins: int = field(default=0)                # Number of range bins
    adc_start_bin: int = field(default=0)             # Starting bin for ADC sampling
    adc_end_bin: int = field(default=0)               # Ending bin for ADC sampling
    fast_time_start: float = field(default=0.0)       # Starting fast time in seconds
    fast_time_end: float = field(default=0.0)         # Ending fast time in seconds

    #PLATFORM STATE
    platform_lat: float = field(default=0.0)          # Platform latitude in degrees
    platform_long: float = field(default=0.0)         # Platform longitude in degrees  
    platform_alt: float = field(default=0.0)          # Platform altitude in meters
    platform_vel_x: float = field(default=0.0)        # Platform velocity in x
    platform_vel_y: float = field(default=0.0)        # Platform velocity in y
    platform_vel_z: float = field(default=0.0)        # Platform velocity in z
    platform_pitch: float = field(default=0.0)        # Platform pitch in degrees
    platform_roll: float = field(default=0.0)         # Platform roll in degrees
    platform_yaw: float = field(default=0.0)          # Platform yaw in degrees
    platform_pitch_rate: float = field(default=0.0)   # Platform pitch rate in degrees/s
    platform_roll_rate: float = field(default=0.0)    # Platform roll rate in degrees/s
    platform_yaw_rate: float = field(default=0.0)     # Platform yaw rate in degrees/s
    platform_heading: float = field(default=0.0)      # Platform heading in degrees
    platform_true_north: float = field(default=0.0)   # Platform true north in degrees   

    #BEAM & ANTENNNA PARAMETERS
    beamID: int = field(default=0)                    # Identifier for the beam
    beamType: int = field(default=1)                  # Type of the beam
    elevation: float = field(default=0.0)             # Elevation angle in degrees
    azimuth: float = field(default=0.0)               # Azimuth angle in degrees
    azimuth_beamwidth: float = field(default=0.0)     # Azimuth beamwidth in degrees
    elevation_beamwidth: float = field(default=0.0)   # Elevation beamwidth in degrees
    num_az_beams: int = field(default=0)              # Number of azimuth beams
    num_el_beams: int = field(default=0)              # Number of elevation beams
    scan_pattern: int = field(default=0)              # Scan pattern identifier

    #TARGET PARAMETERS
    targetID: int = field(default=0)                  # Identifier for the target
    target_range: float = field(default=0.0)          # Target range in meters
    target_velocity: float = field(default=0.0)       # Target velocity in m/s
    target_rcs: float = field(default=0.0)            # Target RCS in linear scale
    target_type: int = field(default=0)               # Target type identifier
    target_azimuth: float = field(default=0.0)        # Target azimuth angle in degrees
    target_elevation: float = field(default=0.0)      # Target elevation angle in degrees
    target_snr: float = field(default=0.0)            # Target signal-to-noise ratio in dB

    #CLUTTER & NOISE PARAMETERS
    globalNoisePower: float = field(default=0.0)      # Global noise power in Watts
    clutterPower: float = field(default=0.0)          # Clutter power in Watts
    noiseModel: int = field(default=0)                # Noise model identifier
    clutterType: int = field(default=0)               # Clutter type identifier
    seaState: int = field(default=0)                  # Sea state identifier (if applicable)

    #IQ Metadata
    dataformat: int = field(default=0)                # Data format identifier
    endianness: int = field(default=0)                # Endianness identifier
    iqOrder: int = field(default=0)                   # IQ order identifier
    numChannels: int = field(default=1)               # Number of channels
    channelMap: list = field(default_factory=list)    # Mapping of channels to data streams
    totalSamples: int = field(default=0)              # Total number of samples in the IQ data
    fileSizeBytes: int = field(default=0)             # Size of the IQ data file in bytes

    #FILE METADATA
    headerSize: int = field(default=0)                # Size of the header in bytes
    timeStamp: float = field(default=0.0)             # Timestamp of data collection in seconds since epoch
    frameID: int = field(default=0)                   # Identifier for the data frame
    scenarioID: int = field(default=0)                # Identifier for the scenario
    generatorVersion: str = field(default="1.0")      # Version of the data generator software
