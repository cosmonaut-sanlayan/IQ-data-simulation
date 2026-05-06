#ifndef RADAR_CONFIG_H
#define RADAR_CONFIG_H

class RADAR_config{
    public:
        double frequency_min = 9.8e9;                 // Minimum frequency in Hz
        double frequency_max = 10e9;                  // Maximum frequency in Hz
        double velocity_max = 25.0;                   // Maximum velocity in m/s
        double fs = 400e6;                            // Sampling frequency in Hz
        double pulse_width = 0.5e-6;                  // Pulse width in seconds
        double fc = 9.9e9;                            // Carrier frequency in Hz
        double dwell_time = 388e-3;                   // Dwell time in seconds
        double azimuth_beamwidth = 7.0;              // Azimuth beamwidth in degrees
        double elevation_beamwidth = 15.0;           // Elevation beamwidth in degrees
        double elevation_angle = 30.0;               // Elevation angle in degrees
        double azimuth_angle = 110.0;               // Azimuth angle in degrees

        // Transmitter parameters
        double PT = 112;                               // Transmitted power in Watts
        double G = 30;                                // Antenna gain (linear scale)

        // Receiver parameters
        double noise_figure_dB = 5;                  // Noise figure in dB
        double noise_figure_linear;                 // Noise figure in linear scale 
}