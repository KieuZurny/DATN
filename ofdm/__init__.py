"""
OFDM Baseband Physical Layer Package.

Provides transmitter, wireless channel, receiver, and dataset generation
tailored for radio modulation recognition with CNNs.
"""

from ofdm.config import OFDMConfig
from ofdm.modulation import (
    BITS_PER_SYMBOL,
    SCALE_FACTORS,
    get_bits_per_symbol,
    get_constellation,
    modulate_bits,
    demodulate_symbols,
    demodulate_symbols_ml,
    calculate_ber,
    calculate_evm,
)
from ofdm.transmitter import (
    generate_preamble,
    ofdm_modulate_symbol,
    assemble_frame,
    generate_tx_frame,
)
from ofdm.channel import (
    generate_rayleigh_taps,
    add_awgn_noise,
    apply_channel,
)
from ofdm.receiver import (
    disassemble_frame,
    ofdm_demodulate,
    estimate_channel_ls,
    equalize_zf,
    process_rx_frame,
    compute_true_channel_response,
    compute_channel_nmse,
)
from ofdm.dataset import (
    normalize_window_rms,
    complex_to_iq_tensor,
    simulate_single_frame,
    partition_frame_splits,
    generate_dataset,
    validate_dataset_bundle,
    load_dataset,
)

__all__ = [
    "OFDMConfig",
    "BITS_PER_SYMBOL",
    "SCALE_FACTORS",
    "get_bits_per_symbol",
    "get_constellation",
    "modulate_bits",
    "demodulate_symbols",
    "demodulate_symbols_ml",
    "calculate_ber",
    "calculate_evm",
    "generate_preamble",
    "ofdm_modulate_symbol",
    "assemble_frame",
    "generate_tx_frame",
    "generate_rayleigh_taps",
    "add_awgn_noise",
    "apply_channel",
    "disassemble_frame",
    "ofdm_demodulate",
    "estimate_channel_ls",
    "equalize_zf",
    "process_rx_frame",
    "compute_true_channel_response",
    "compute_channel_nmse",
    "normalize_window_rms",
    "complex_to_iq_tensor",
    "simulate_single_frame",
    "partition_frame_splits",
    "generate_dataset",
    "validate_dataset_bundle",
    "load_dataset",
]

