"""
Unit Tests for Channel Estimation and Equalization.

Covers:
- Requirement 6.d: LS channel estimation from preamble in noiseless channel recovers exact H_true.
- Requirement 6.h: Receiver API takes only received signal and known preamble;
  no payload labels, payload bits, or H_true are passed to receiver.
- ZF equalization achieves BER=0 in noiseless multipath channel.
"""

import numpy as np
from ofdm.channel import generate_rayleigh_taps
from ofdm.modulation import calculate_ber, calculate_evm, demodulate_symbols
from ofdm.transmitter import generate_preamble, generate_tx_frame
from ofdm.receiver import (
    compute_channel_nmse,
    compute_true_channel_response,
    estimate_channel_ls,
    process_rx_frame,
)


def test_noiseless_ls_estimation_and_equalization():
    """Verify that LS estimation recovers H_true exactly and ZF recovers payload with BER=0 in noiseless channel."""
    nfft = 64
    cp = 16
    num_payload = 2
    rng = np.random.default_rng(2026)

    # Known preamble
    known_preamble = generate_preamble(nfft, seed=42)

    # Transmit frame
    tx_signal, tx_bits, tx_payload_freq, _ = generate_tx_frame(
        mod_type="16QAM",
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
        rng=rng,
        preamble_seed=42,
        norm="ortho",
    )

    # Multipath FIR channel
    h_taps = generate_rayleigh_taps(num_taps=8, pdp="uniform", rng=rng)
    H_true = compute_true_channel_response(h_taps, nfft=nfft)

    # Filtered signal (noiseless)
    rx_signal = np.convolve(tx_signal, h_taps)

    # Run receiver with zf_epsilon=0.0 for exact unregularized ZF in noiseless test
    raw_A, raw_B, raw_C, h_hat = process_rx_frame(
        rx_signal=rx_signal,
        known_preamble_freq=known_preamble,
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
        zf_epsilon=0.0,
        norm="ortho",
    )

    # 1. Verify channel estimation accuracy: H_hat must match H_true exactly
    nmse = compute_channel_nmse(h_hat, H_true)
    assert nmse < 1e-14, f"Noiseless LS NMSE {nmse} was larger than 1e-14"

    # 2. Verify equalization: Branch C must recover transmitted symbols with BER=0
    rx_bits_C = demodulate_symbols(raw_C, "16QAM")
    ber_C = calculate_ber(tx_bits, rx_bits_C)
    assert ber_C == 0.0, f"Noiseless ZF equalized BER was {ber_C}, expected 0.0"

    evm_C = calculate_evm(tx_payload_freq.reshape(-1), raw_C)
    assert evm_C < 1e-12, f"Noiseless equalized EVM {evm_C} exceeded threshold"

    # Also verify regularized ZF (zf_epsilon=1e-10) introduces only small bias O(epsilon)
    raw_A_reg, raw_B_reg, raw_C_reg, _ = process_rx_frame(
        rx_signal=rx_signal,
        known_preamble_freq=known_preamble,
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
        zf_epsilon=1e-10,
        norm="ortho",
    )
    evm_reg = calculate_evm(tx_payload_freq.reshape(-1), raw_C_reg)
    assert evm_reg < 1e-8, f"Regularized ZF EVM {evm_reg} was larger than 1e-8"


def test_receiver_api_has_no_label_or_oracle_leakage():
    """Test requirement 6.h: Verify receiver function signatures.

    Ensure process_rx_frame and estimate_channel_ls do not have parameters
    for mod_type, labels, payload bits, or true channel.
    """
    import inspect

    sig_process = inspect.signature(process_rx_frame)
    param_names = set(sig_process.parameters.keys())

    forbidden_params = {"mod_type", "label", "labels", "tx_bits", "h_true", "h_taps", "constellation"}
    overlap = param_names & forbidden_params
    assert len(overlap) == 0, f"process_rx_frame contains forbidden oracle parameters: {overlap}"

    sig_estimate = inspect.signature(estimate_channel_ls)
    est_params = set(sig_estimate.parameters.keys())
    assert est_params == {"y_preamble_freq", "x_preamble_freq"}


def test_equalization_reduces_dispersion_in_moderate_snr():
    """Verify that in moderate SNR (15 dB Rayleigh), Branch C EVM is significantly lower than Branch B EVM."""
    nfft = 64
    cp = 16
    rng = np.random.default_rng(2026)
    known_preamble = generate_preamble(nfft, seed=42)

    tx_signal, tx_bits, tx_payload_freq, _ = generate_tx_frame(
        mod_type="16QAM",
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=2,
        rng=rng,
        norm="ortho",
    )

    h_taps = generate_rayleigh_taps(num_taps=8, pdp="uniform", rng=rng)
    filtered = np.convolve(tx_signal, h_taps)

    # Add 15 dB AWGN
    from ofdm.channel import add_awgn_noise
    rx_signal, _, _ = add_awgn_noise(filtered, snr_db=15.0, rng=rng)

    raw_A, raw_B, raw_C, _ = process_rx_frame(
        rx_signal=rx_signal,
        known_preamble_freq=known_preamble,
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=2,
    )

    tx_symbols_flat = tx_payload_freq.reshape(-1)
    evm_B = calculate_evm(tx_symbols_flat, raw_B)
    evm_C = calculate_evm(tx_symbols_flat, raw_C)

    # Branch B is un-equalized (distorted by channel fading), so EVM_B is typically > 0.5
    # Equalization should significantly reduce EVM
    assert evm_C < evm_B, f"Equalization failed to improve EVM: EVM_C={evm_C:.3f}, EVM_B={evm_B:.3f}"
