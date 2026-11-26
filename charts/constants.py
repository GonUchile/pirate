"""CHARTS system constants used by charts/.

Source of truth: github.com/charts-experiment/charts-constants (`charts_constants/constants.py`, commit c5a9667,
2026-10-27), and the X-engine → pirate send plan of kotekan (branch feat/pirate-network-send, PIRATE_SEND_PLAN.md,
2026-11-20). The values are copied here so that charts/ does not depend on that package (it needs astropy);
`check_against_package()` compares them when the package is installed.

Everything older in charts/ (simulated groups 1-3, the 64- and 256-beam tests up to 2026-11-19) used an
approximate grid: samples of 1.000 ms and 672 coarse channels spread over 300.0-501.6 MHz (0.30045 MHz each). The
configs for those runs are in 06_configs/legacy_1ms/.
"""
import numpy as np

# --- dispersion ----------------------------------------------------------------------------------------------
K_DM = 4148.741601                      # s MHz^2 / (pc cm^-3)  (charts-constants K_DM): for simulating
# pirate's own constant (include/pirate/constants.hpp k_dm = 4.148808e6 ms). The DMs pirate reports are in its
# convention: convert them to delays with this one. The difference (1.6e-5 relative) is negligible.
PIRATE_K_DM = 4148.808

# --- F-engine ------------------------------------------------------------------------------------------------
ADC_SAMPLING_FREQ_HZ = 2457.6e6
FPGA_NUM_SAMP_FFT = 8192
DELTA_TIME_S = FPGA_NUM_SAMP_FFT / ADC_SAMPLING_FREQ_HZ        # 10/3 µs per spectrum (charts-constants DELTA_TIME)
COARSE_WIDTH_MHZ = ADC_SAMPLING_FREQ_HZ / 1e6 / FPGA_NUM_SAMP_FFT   # 0.3 MHz exactly

# --- band (analog chain 0) -----------------------------------------------------------------------------------
FIRST_BIN = 1000                        # FFT bin of the lowest coarse channel
N_COARSE = 672                          # bins 1000-1671
COARSE_CENTRES_MHZ = (FIRST_BIN + np.arange(N_COARSE)) * COARSE_WIDTH_MHZ      # 300.0 ... 501.3 MHz
BAND_LO_EDGE_MHZ = COARSE_CENTRES_MHZ[0] - COARSE_WIDTH_MHZ / 2                # 299.85 MHz
BAND_HI_EDGE_MHZ = COARSE_CENTRES_MHZ[-1] + COARSE_WIDTH_MHZ / 2               # 501.45 MHz
BAND_EDGES_MHZ = (round(float(BAND_LO_EDGE_MHZ), 6), round(float(BAND_HI_EDGE_MHZ), 6))            # pirate zone_freq_edges

# --- up-channelization (after beamforming) -------------------------------------------------------------------
UPCHAN_FACTOR = 32
N_FINE = N_COARSE * UPCHAN_FACTOR       # 21504; fine index = coarse index × 32 + upchan index, 0 = lowest frequency
FINE_WIDTH_MHZ = COARSE_WIDTH_MHZ / UPCHAN_FACTOR                              # 9.375 kHz
# Physical centres: each coarse channel (centre f_c, width 0.3 MHz) splits into 32 fine channels covering
# [f_c - 0.15, f_c + 0.15]. (charts-constants UPCHANNELIZED_FREQ = linspace(300, 501.6, 21504) uses 300.0 as the
# lower edge instead; asked to the X-engine team.)
FINE_CENTRES_MHZ = BAND_LO_EDGE_MHZ + (np.arange(N_FINE) + 0.5) * FINE_WIDTH_MHZ
F_TOP_MHZ = float(FINE_CENTRES_MHZ[-1])          # 501.4453 MHz: highest channel; reference of t_top in the real system

# --- FRB time sample and pirate protocol --------------------------------------------------------------------
SEQ_PER_FRB_SAMPLE = 320                # F-engine spectra per FRB sample (×32 up-channelization, ×10 integration)
FRB_TSAMP_S = SEQ_PER_FRB_SAMPLE * DELTA_TIME_S                                # 1.0667 ms (exact)
# pirate needs an integer dt_ns_per_seq; 10/3 µs is not one. Provisional value agreed in the send plan: 3333 ns
# (time per sample 1.06656 ms, 1e-4 relative; absolute time drifts ~8.6 s/day, so triggers go back in seq units).
DT_NS_PER_SEQ = 3333
PIRATE_TSAMP_MS = DT_NS_PER_SEQ * SEQ_PER_FRB_SAMPLE / 1e6                     # 1.06656 ms: what pirate uses
MINICHUNK_SAMPLES = 256
CHUNK_SAMPLES = 2048                    # pirate time_samples_per_chunk
CHUNK_S = CHUNK_SAMPLES * PIRATE_TSAMP_MS / 1e3                                # 2.184 s
SEQ_ALIGN = CHUNK_SAMPLES * SEQ_PER_FRB_SAMPLE  # 655360: the first seq must be a multiple (else the first chunk is masked)

# --- array (deployment V1) ----------------------------------------------------------------------------------
N_ANTENNAS_V1 = 64                      # V1: 64 antennas, 1 polarization, 128 beams, one X-engine node
N_POL_V1 = 1
N_BEAMS_V1 = 128
N_ANTENNAS_FULL = 256                   # charts-constants CHARTS_N_ANTENNAS
ANTENNA_SPACING_M = 0.6
# Antenna gain and beam widths (E and H planes, degrees) by frequency, charts-constants ANTENNA_SPECS
ANTENNA_SPECS = {300e6: {"BW_E": 92.0, "BW_H": 66.0, "gain_dBi": 8.7},
                 400e6: {"BW_E": 108.0, "BW_H": 74.0, "gain_dBi": 7.75},
                 500e6: {"BW_E": 120.0, "BW_H": 87.0, "gain_dBi": 7.0}}

# --- old approximate grid (simulated groups 1-3 and runs up to 2026-11-19) ---------------------------------
LEGACY_TSAMP_S = 1.0e-3
LEGACY_BAND_EDGES_MHZ = (299.8497764530551, 501.7502235469449)     # 672 centres from 300.0 to 501.6 MHz, × 32
LEGACY_F_TOP_MHZ = 501.6                # t_top of the group-2/3 manifests = arrival at 501.6 MHz
LEGACY_DT_NS_PER_SEQ = 5000


def delay_s(dm, f_mhz, f_ref_mhz):
    """Dispersion delay (s) at f_mhz relative to f_ref_mhz."""
    return K_DM * np.asarray(dm) * (np.asarray(f_mhz, float) ** -2 - f_ref_mhz ** -2)


def check_against_package():
    """Compares these values with the installed charts_constants package. Returns a list of differences."""
    import charts_constants as cc
    checks = [("K_DM", K_DM, cc.K_DM.value), ("DELTA_TIME", DELTA_TIME_S, cc.DELTA_TIME),
              ("channel width", COARSE_WIDTH_MHZ, cc.CHARTS_CHANNEL_WIDTH_MHZ),
              ("N coarse", N_COARSE, cc.CHARTS_N_FREQ), ("upchan", UPCHAN_FACTOR, cc.UPCHANNELIZED_FACTOR),
              ("lowest centre", COARSE_CENTRES_MHZ[0], cc.FREQ[0]), ("highest centre", COARSE_CENTRES_MHZ[-1], cc.FREQ[-1]),
              ("antennas", N_ANTENNAS_FULL, cc.CHARTS_N_ANTENNAS), ("spacing", ANTENNA_SPACING_M, cc.CHARTS_ANTENNA_SPACING_M)]
    return [(n, a, b) for n, a, b in checks if not np.isclose(a, b, rtol=1e-9)]


if __name__ == "__main__":
    print(f"spectrum {DELTA_TIME_S * 1e6:.6f} µs, FRB sample {FRB_TSAMP_S * 1e3:.6f} ms (pirate {PIRATE_TSAMP_MS:.5f} ms), "
          f"chunk {CHUNK_S:.4f} s")
    print(f"coarse {COARSE_CENTRES_MHZ[0]:.3f}-{COARSE_CENTRES_MHZ[-1]:.3f} MHz × {COARSE_WIDTH_MHZ} MHz, "
          f"edges {BAND_EDGES_MHZ}, fine {FINE_WIDTH_MHZ * 1e3:.4f} kHz, top fine centre {F_TOP_MHZ:.4f} MHz")
    try:
        diff = check_against_package()
        print("charts_constants: OK" if not diff else f"charts_constants differs: {diff}")
    except ImportError:
        print("charts_constants not installed: not compared")
