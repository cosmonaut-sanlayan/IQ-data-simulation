import socket
import struct
import threading
import queue
import time
import numpy as np
from enum import IntEnum

headerDtype = np.dtype([
    # ================= MSG_HEADER =================
    ("msgId", "<u2"),
    ("timestamp", "<u8"),
    ("MsgSize", "<u2"),
    ("src", "u1"),
    ("dest", "u1"),
    ("reserved1", "u2"),


    # ================= DWELL_DATA (Top Level) =================
    ("dwellID", "<u4"),
    ("operatingMode", "u1"),      # modeID in C
    ("dwellTime", "<f4"),

    # ================= PLATFORM_PARAMETERS =================
    ("platformLat", "<f4"),       # latitude
    ("platformLong", "<f4"),      # Longitude
    ("platformAlt", "<f4"),       # Altitude
    ("platformPitch", "<f4"),     # Pitch
    ("platformRoll", "<f4"),      # Roll
    ("platformYaw", "<f4"),       # Yaw
    ("platformVx", "<f4"),        # Vx
    ("platformVy", "<f4"),        # Vy
    ("platformVz", "<f4"),        # Vz
    ("platformPitchRate", "<f4"), # pitch_rate
    ("platformRollRate", "<f4"),  # roll_rate
    ("platformYawRate", "<f4"),   # yaw_rate
    ("platformMagHeading", "<f4"),# magnetic_heading
    ("platformTrueNorth", "<f4"), # true_Heading
    ("satTime", "<u4"),
    ("satDate", "<u4"),

    # ================= SP_PARAMETERS =================
    ("rangeMin", "<f4"),          # range_Min
    ("rangeMax", "<f4"),          # range_Max
    ("globalNoise", "<f4"),
    ("mtiType", "u1"),            # mtiType
    ("windowSize", "u1"),         # windowSize
    ("cfarType", "u1"),           # cfarType
    ("guardCellSize", "u1"),      # gapSize in C
    ("gapSize", "u1"),
    ("cfarThreshold", "<f4"),     # cfarThreshold
    ("trimmedMeanFlag","u2"),
    ("osRank","u2"),
    ("PFA","f4"),
    ("slbThreshold", "<f4"),      # slbThreshold
    ("reserved2", "u2"),           # reserved2
    ("reserved3", "u1"),           # reserved3

    # ================= WAVEFORM_PARAMETERS =================
    ("targetID", "u1"),            # final
    ("waveformNum", "u1"),        # waveformNumber
    ("waveformType", "u1"),       # waveformType

    ("samplingFreq", "<f4"),       # sampling frequency
    ("radarFreq", "<f4"),         # carrierFrequency (GHz)
    ("bandwidth", "<f4"),         # bandwidth (MHz)
    ("pulseWidth", "<f4"),        # pulseWidth (µs)
    ("pulseRepFreq", "<f4"),      # prf

    ("totalPulses", "<u2"),       # nbPulses
    ("rangeBins", "u4"),            # rangebins

    ("adcStartRangeBin", "<f4"),  # adcStartRng
    ("adcEndRangeBin", "<f4"),    # adcEndRng

    ("agc1", "<f4"),
    ("agc2", "<f4"),
    ("agc3", "<f4"),
    ("agc4", "<f4"),

    ("mstc", "<f4"),

    ("mode_op_cal", "u1"),        # mode
    ("path_tx_bite", "u1"),       # path

    ("biteAttn", "<f4"),
    ("biteDelay", "<f4"),

    # ================= BEAM_PARAMETERS =================
    ("beamType", "u1"),  # beamNumber
    ("panelNumber", "u1"),            # panelNumber
    ("beamNumber", "u1"),

    ("beamAzAngle", "<f4"),       # azimuth
    ("beamElAngle", "<f4"),       # elevation

    ("azBeamWidth", "<f4"),       # azimuthBeamwidth
    ("elBeamWidth", "<f4"),       # elevationBeamwidth

    # ================= DWELL_DATA (Nb_detection) =================
    ("noOfDetectionsOnlyForDRX", "u1"),           # Saniya add this one

    # ================= IqGenerationParams [10] =================
    # This creates a nested array of 10 elements within the struct
    ("iq_gen_param", [
        ("time", "<u4"),
        ("range", "<f4"),
        ("azi", "<f4"),
        ("ele", "<f4"),
        ("delta_azi", "<f4"),
        ("delta_ele", "<f4"),
        ("range_rate", "<f4")
    ], (10,))
])

headerSize = headerDtype.itemsize
print(f"Total Packed Size: {headerSize} bytes")

class Channel(IntEnum):
    SUM   = 1
    AZM   = 2
    ELV   = 3
    GUARD = 4

class RadarIQEngine:

    def __init__(self, header):

        self.header = np.array([header], dtype=headerDtype)
        # self.print_header_fields(self.header,dtype=headerDtype)
        # print(self.header["totalPulses"],self.header["rangeBins"])
        # ===== Radar constants =====
        self.velocityOfLight = 3e8
        self.rng = np.random.default_rng(2)
        # ===== Header parameters =====
        self.fs = float(self.header["samplingFreq"][0]) * 1e6
        self.pri = 1 / (float(self.header["pulseRepFreq"][0]) * 1e3)
        self.radarFreq = float(self.header["radarFreq"][0]) * 1e9

        self.adcStartRangeBin = int(self.header["adcStartRangeBin"][0])
        self.adcEndRangeBin = int(self.header["adcEndRangeBin"][0])

        self.T = float(self.header["pulseWidth"][0]) * 1e-6
        self.B = float(self.header["bandwidth"][0]) * 1e6
        self.no_pulses = int(self.header["totalPulses"][0])

        # ===== Derived parameters =====
        self.range_res = 3e8 / (2 * self.B)
        self.rangeBins = int(self.header["rangeBins"][0])
        # self.rangeBins = 512

        # print("ADC window:", self.adcStartRangeBin, self.adcEndRangeBin)
        # print("Range bins:", self.rangeBins)

        # ===== Signal buffer (2D) =====
        self.data = np.zeros(
            (self.no_pulses, self.rangeBins),
            dtype=np.complex64
        )
        # self.targetPower = np.random.uniform(-25, -20)  # target between -30 and -20 dB 20
        # self.noisePower = np.random.uniform(-50, -30)  # noise between -50 and -40 dB 5
        # self.seaClutterPower = np.random.uniform(-35, -20)  # clutter between -35 and -20 dB 10
        

        self.targetPower = 20  # target between -30 and -20 dB np.random.uniform(15, 25)
        self.noisePower = 5 # noise between -50 and -40 dB 5 np.random.uniform(30, 40) 
        self.seaClutterPower = 10 # clutter between -35 and -20 dB 10 np.random.uniform(15,35) 

        # ===== Generate chirp =====
        self.chirp = self._generate_chirp()

    def print_header_fields(self,header, dtype):
        """
        Print all header fields in the exact order defined in dtype.
        Supports nested arrays like iq_gen_param.
        """

        # If header is structured array with shape (1,)
        if isinstance(header, np.ndarray) and header.shape == (1,):
            header = header[0]

        for field in dtype.names:

            value = header[field]
            field_dtype = dtype[field]

            # Handle nested structured array (like iq_gen_param)
            if field_dtype.subdtype is not None:
                base_dtype, shape = field_dtype.subdtype

                print(f"{field}:")

                for i in range(shape[0]):
                    print(f"  [{i}]")

                    for subfield in base_dtype.names:
                        print(f"    {subfield}: {value[i][subfield]}")

            else:
                print(f"{field}: {value}")

    # ------------------------------------------------
    # Chirp generation
    # ------------------------------------------------
    def _generate_chirp(self):

        t = np.arange(0, self.T, 1 / self.fs)

        phase = np.pi * (self.B / self.T) * t ** 2

        chirp = np.exp(1j * phase).astype(np.complex64)
        # chirp.tofile( f"chirp_{len(chirp)}.bin")
        return chirp

    # ------------------------------------------------
    # Utility
    # ------------------------------------------------
    def db_to_linear(self, db):

        return 10 ** (db / 40)

    def db_power_to_amplitude(self, db):
        return np.sqrt(10 ** (db / 10))

    # ------------------------------------------------
    # Target reflection (called externally)
    # ------------------------------------------------
    def object_reflection(self, target_range, velocity):

        Fs = self.fs
        pulse_len = len(self.chirp)

        effective_range = target_range - self.adcStartRangeBin

        delay_samples = int(
            np.round((2 * effective_range / self.velocityOfLight) * Fs)
        )

        if delay_samples < 0:
            return

        if delay_samples + pulse_len >= self.rangeBins:
            return

        amp = self.db_to_linear(self.targetPower) # conversion from dB to amplitude done in utility function
        # print(f"target amplitude {amp:.3f}")
        lambda_radar = self.velocityOfLight / self.radarFreq
        fd = 2 * velocity / lambda_radar # (self.velocityOfLight) / self.B
        # print("print doppler frequency of target: ", fd)
        phase_vec = np.exp(
            1j * 2 * np.pi * fd * self.pri * np.arange(self.no_pulses)
        )

        for p in range(self.no_pulses):

            self.data[p, delay_samples:delay_samples + pulse_len] += \
                amp * phase_vec[p] * self.chirp

    # ------------------------------------------------
    # Noise
    # ------------------------------------------------
    def add_complex_awgn(self):

        sigma = self.db_to_linear(self.noisePower) # conversion from dB to amplitude done in utility function
        # print("noise amplitude:", sigma)
        noise = sigma * (
            np.random.randn(*self.data.shape) +
            1j * np.random.randn(*self.data.shape)
        )

        self.data += noise.astype(np.complex64)

    # ------------------------------------------------
    # Sea clutter
    # ------------------------------------------------

    def add_sea_clutter(self):
        clutterProbability = 0.2

        if self.rng.random() > clutterProbability:
            return

        i0 = 40
        i1 = min(450, self.rangeBins)

        k = 2.0
        lam = 0.2

        kernel = np.exp(-np.linspace(0, 5, 5))
        kernel /= kernel.sum()

        desired_power = self.db_to_linear(self.seaClutterPower) # conversion from dB to amplitude done in utility function

        # print("clutter amplitude:", desired_power)
        slow_fading = 1.0

        for p in range(self.no_pulses):

            intensity = self.rng.gamma(k, lam / k, size=(i1 - i0))

            amplitude = np.sqrt(intensity)

            phase = 2 * np.pi * self.rng.random(i1 - i0)

            clutter = amplitude * np.exp(1j * phase)

            clutter = np.convolve(clutter, kernel, mode="same")

            current_power = np.mean(np.abs(clutter) ** 2)

            if current_power > 0:
                clutter *= np.sqrt(desired_power / current_power)

            slow_fading *= (1 + 0.02 * self.rng.standard_normal())

            slow_fading = np.clip(slow_fading, 0.1, 10)

            self.data[p, i0:i1] += clutter.astype(np.complex64) * slow_fading

# ------------------------------------------------
# Multi Channel Data Generation with Noise
# ------------------------------------------------
    def generate_multichannel_frame(self, targets, theta):
        channels = {
            Channel.SUM: 0,
            Channel.AZM: theta,
            Channel.ELV: 0.5 * theta,
            Channel.GUARD: 20.0,
        }

        results = {}
        a = time.time_ns()
        for ch, offset in channels.items():

            # self.data[:] = 0
            self.data.fill(0)
            original_power = self.targetPower
            self.targetPower = original_power - offset
            # print(f"\nGenerating channel values: {ch.name} with offset  {offset} (target power: {self.targetPower})")

            # print(f"\nGenerating channel dB values: {ch.name} with offset  {self.db_to_linear(offset)} dB (target power: {self.db_to_linear(self.targetPower):.3f})")
            for tgt in targets:

                R = tgt["range"]
                V = tgt["velocity"]

                if R < self.adcStartRangeBin or R > self.adcEndRangeBin:
                    continue

                self.object_reflection(R, V)
                b = time.time_ns()
                # print(f"object_reflection dwell {int(self.header['dwellID'])} for {(b-a)*1e-6} msec: ")

            self.add_complex_awgn()

            self.add_sea_clutter()


            self.targetPower = original_power

            results[ch] = self.data.copy()

        return results

# ------------------------------------------------
# Save Binary  Channels Data
# ------------------------------------------------
    def save_bin_mode(self, channels_data, dwell_id, frame_idx, output_path):
        """
        Save full frame in block format:
        Header -> SUM -> AZM -> ELV -> GUARD
        """

        # Create temporary header copy for writing
        header_to_write = self.header.copy()
        header_to_write[0]["dwellID"] = dwell_id

        with open(output_path, "wb") as f:
            # Write header
            f.write(header_to_write.tobytes())

            # Write channel matrices
            for ch in Channel:
                f.write(channels_data[ch].tobytes())
