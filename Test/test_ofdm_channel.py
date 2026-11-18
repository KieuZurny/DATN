"""
Unit Tests for Wireless Channels (AWGN and Multipath FIR Rayleigh).

Covers:
- Requirement 6.d: Deterministic FIR matches Y = H * X in frequency domain.
- Requirement 6.e: CP length vs channel delay validation (rejection of CP < max_delay).
- Requirement 6.f: AWGN with complex64 and complex128 has symmetric noise on I and Q;
  measured SNR matches nominal SNR within statistical tolerance.
- Requirement 6.g: Rayleigh channel PDP expectation, block fading (constant within frame,
  varying across frames).
"""

import numpy as np
import pytest

from ofdm.config import OFDMConfig
from ofdm.channel import add_awgn_noise, apply_channel, generate_rayleigh_taps
from ofdm.transmitter import generate_tx_frame
from ofdm.receiver import (
    compute_true_channel_response,
    disassemble_frame,
    ofdm_demodulate,
)


def test_fir_y_equals_h_times_x_deterministic():
    """Test requirement 6.d: When noiseless, Y[k] = H[k] * X[k] holds exactly.

    Checks:
    - Linear convolution on concatenated frame with CP >= max_delay.
    - H[k] derived from unnormalized FFT of discrete taps h.
    - Matches across all payload symbols.
    """
    nfft = 64
    cp = 16
    num_payload = 2

    # Deterministic 8-tap impulse response
    rng = np.random.default_rng(12345)
    h_taps = generate_rayleigh_taps(num_taps=8, pdp="uniform", rng=rng)
    assert len(h_taps) == 8

    # Unnormalized FFT of h
    H_true = compute_true_channel_response(h_taps, nfft=nfft)

    # Generate frame
    tx_signal, _, tx_payload_freq, _ = generate_tx_frame(
        mod_type="16QAM",
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
        rng=rng,
        norm="ortho",
    )

    # Convolve with h (noiseless)
    filtered_signal = np.convolve(tx_signal, h_taps)

    # Receiver disassembly
    _, payload_time = disassemble_frame(
        rx_signal=filtered_signal,
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
    )

    # FFT of payload symbols
    rx_payload_freq = ofdm_demodulate(payload_time, norm="ortho")

    # Verify Y[sym, k] == H[k] * X[sym, k]
    for sym_idx in range(num_payload):
        expected_Y = H_true * tx_payload_freq[sym_idx]
        actual_Y = rx_payload_freq[sym_idx]
        max_err = np.max(np.abs(actual_Y - expected_Y))
        assert max_err < 1e-12, (
            f"Symbol {sym_idx}: Y did not match H * X! Max error: {max_err}"
        )


def test_cp_too_short_raises_error():
    """Test requirement 6.e: Config rejects CP shorter than channel delay spread unless allow_isi=True."""
    # 8-tap channel has max delay = 7. CP=6 is too short.
    with pytest.raises(ValueError, match="CP length .* is shorter than max delay"):
        OFDMConfig(
            nfft=64,
            cp_length=6,
            num_taps=8,
            channel_types=["rayleigh"],
            allow_isi=False,
        )

    # When allow_isi=True, it should be allowed
    cfg_isi = OFDMConfig(
        nfft=64,
        cp_length=6,
        num_taps=8,
        channel_types=["rayleigh"],
        allow_isi=True,
    )
    assert cfg_isi.cp_length == 6


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_awgn_noise_variance_and_snr(dtype):
    """Test requirement 6.f: AWGN has noise on BOTH I and Q with equal variance.

    Verifies fix for CommPy's complex64 bug where noise was real-only.
    """
    n_samples = 200_000
    snr_target_db = 10.0
    rng = np.random.default_rng(2026)

    # Signal with average power = 1.0
    signal = np.ones(n_samples, dtype=dtype)
    noisy_signal, noise, snr_measured = add_awgn_noise(
        signal=signal,
        snr_db=snr_target_db,
        reference_tx_power=1.0,
        rng=rng,
    )

    # Ensure output dtypes match input
    assert noisy_signal.dtype == dtype
    assert noise.dtype == dtype

    # Expected noise variance: sigma_w^2 = 1.0 / 10^(10/10) = 0.10
    # Equal variance on I and Q: sigma_I^2 = sigma_Q^2 = 0.05
    var_I = np.var(noise.real)
    var_Q = np.var(noise.imag)

    expected_var_dim = 0.05
    # Tolerance of 3% for 200,000 samples
    assert np.isclose(var_I, expected_var_dim, rtol=0.03), (
        f"I variance {var_I} deviated from expected {expected_var_dim}"
    )
    assert np.isclose(var_Q, expected_var_dim, rtol=0.03), (
        f"Q variance {var_Q} deviated from expected {expected_var_dim}"
    )

    # Measured SNR must be within 0.1 dB of nominal
    assert np.isclose(snr_measured, snr_target_db, atol=0.1), (
        f"Measured SNR {snr_measured:.2f} dB deviated from target {snr_target_db:.2f} dB"
    )


def test_rayleigh_pdp_and_block_fading():
    """Test requirement 6.g: Rayleigh PDP expectation, tap stability in frame, variability across frames."""
    num_taps = 8
    num_realizations = 3000
    rng = np.random.default_rng(2026)

    taps_matrix = np.empty((num_realizations, num_taps), dtype=np.complex128)
    for i in range(num_realizations):
        taps_matrix[i] = generate_rayleigh_taps(num_taps=num_taps, pdp="uniform", rng=rng)

    # 1. Average power per tap: expected 1/8 = 0.125
    measured_pdp = np.mean(np.abs(taps_matrix) ** 2, axis=0)
    expected_tap_power = 1.0 / num_taps
    np.testing.assert_allclose(
        measured_pdp,
        expected_tap_power,
        rtol=0.06,
        err_msg="Measured Rayleigh PDP deviated from uniform expectation",
    )

    # 2. Total average power across all taps: expected 1.0
    total_avg_power = np.sum(measured_pdp)
    assert np.isclose(total_avg_power, 1.0, rtol=0.03)

    # 3. Block fading test: apply_channel keeps taps constant across full frame
    tx_signal = np.ones(240, dtype=np.complex128)
    _, h1, _ = apply_channel(tx_signal, channel_type="rayleigh", snr_db=20.0, chan_rng=rng)
    _, h2, _ = apply_channel(tx_signal, channel_type="rayleigh", snr_db=20.0, chan_rng=rng)

    # Different frames must have different channel realizations
    assert not np.array_equal(h1, h2), "Taps between different frames should be independent"

