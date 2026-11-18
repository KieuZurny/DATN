"""
Unit Tests for OFDM Transmitter-Receiver Chain.

Covers:
- Requirement 6.b: Loopback (no channel/noise) achieves BER=0 and negligible numerical error
  for all modulations, multiple symbols, both CP=0 and CP>0.
- Requirement 6.c: Frame dimensions, CP insertion/removal without losing last symbol,
  safe handling of cp_length=0, and rejection of invalid parameters.
"""

import numpy as np
import pytest

from ofdm.config import OFDMConfig
from ofdm.modulation import calculate_ber, calculate_evm, demodulate_symbols
from ofdm.transmitter import (
    assemble_frame,
    generate_preamble,
    generate_tx_frame,
    ofdm_modulate_symbol,
)
from ofdm.receiver import (
    disassemble_frame,
    ofdm_demodulate,
)


@pytest.mark.parametrize("mod_type", ["QPSK", "16QAM", "64QAM"])
@pytest.mark.parametrize("cp_length", [0, 8, 16])
@pytest.mark.parametrize("num_payload_symbols", [1, 2, 4])
def test_ideal_loopback_ber_zero(mod_type: str, cp_length: int, num_payload_symbols: int):
    """Test requirement 6.b: Back-to-back ideal loopback achieves BER=0.0."""
    nfft = 64
    rng = np.random.default_rng(2026)

    tx_signal, tx_bits, tx_payload_freq, tx_payload_time_no_cp = generate_tx_frame(
        mod_type=mod_type,
        nfft=nfft,
        cp_length=cp_length,
        num_payload_symbols=num_payload_symbols,
        rng=rng,
        preamble_seed=42,
        norm="ortho",
    )

    # In ideal loopback, rx_signal = tx_signal
    preamble_time, payload_time = disassemble_frame(
        rx_signal=tx_signal,
        nfft=nfft,
        cp_length=cp_length,
        num_payload_symbols=num_payload_symbols,
    )

    assert payload_time.shape == (num_payload_symbols, nfft)
    # Payload time samples without CP must match transmitted useful samples exactly
    np.testing.assert_allclose(
        payload_time.reshape(-1),
        tx_payload_time_no_cp,
        atol=1e-14,
        err_msg="Disassembled time samples do not match transmitted useful samples",
    )

    # FFT back to frequency domain
    rx_payload_freq = ofdm_demodulate(payload_time, norm="ortho")
    np.testing.assert_allclose(
        rx_payload_freq,
        tx_payload_freq,
        atol=1e-14,
        err_msg="Recovered frequency symbols do not match transmitted symbols",
    )

    # Demodulate and calculate BER
    rx_bits = demodulate_symbols(rx_payload_freq.reshape(-1), mod_type)
    ber = calculate_ber(tx_bits, rx_bits)
    assert ber == 0.0, f"Ideal loopback BER was {ber}, expected 0.0"

    evm = calculate_evm(tx_payload_freq.reshape(-1), rx_payload_freq.reshape(-1))
    assert evm < 1e-12, f"Ideal loopback EVM {evm} exceeded numerical threshold"


def test_cp_zero_does_not_slice_whole_array():
    """Verify bug fix for CommPy [-0:] issue when cp_length=0."""
    nfft = 64
    freq_sym = np.ones(nfft, dtype=np.complex128)
    sym_with_cp, sym_no_cp = ofdm_modulate_symbol(freq_sym, cp_length=0, norm="ortho")

    # With cp_length=0, symbol_with_cp MUST have length exactly nfft, NOT 2*nfft
    assert len(sym_with_cp) == nfft
    np.testing.assert_array_equal(sym_with_cp, sym_no_cp)


def test_total_frame_sample_count():
    """Verify requirement 6.c: All symbols are accounted for, no dropped last symbol."""
    nfft = 64
    cp = 16
    num_payload = 3
    preamble = generate_preamble(nfft, seed=42)
    payload = np.ones((num_payload, nfft), dtype=np.complex128)

    tx_signal, useful_payload = assemble_frame(
        payload_symbols_freq=payload,
        preamble_freq=preamble,
        cp_length=cp,
        norm="ortho",
    )

    expected_len = (1 + num_payload) * (cp + nfft)  # (1 + 3) * 80 = 320
    assert len(tx_signal) == expected_len
    assert len(useful_payload) == num_payload * nfft  # 3 * 64 = 192

    preamble_time, payload_time = disassemble_frame(
        rx_signal=tx_signal,
        nfft=nfft,
        cp_length=cp,
        num_payload_symbols=num_payload,
    )

    assert len(preamble_time) == nfft
    assert payload_time.shape == (num_payload, nfft)


def test_invalid_parameters_rejected():
    """Verify that invalid DSP dimensions or CP values raise appropriate errors."""
    with pytest.raises(ValueError, match="positive integer"):
        generate_preamble(nfft=-64)

    with pytest.raises(ValueError, match="non-negative integer"):
        ofdm_modulate_symbol(np.ones(64), cp_length=-5)

    with pytest.raises(ValueError, match="cannot exceed"):
        ofdm_modulate_symbol(np.ones(64), cp_length=65)

    with pytest.raises(ValueError, match="cannot exceed nfft"):
        OFDMConfig(nfft=64, cp_length=65)

    with pytest.raises(ValueError, match="fft_norm"):
        OFDMConfig(nfft=64, cp_length=16, fft_norm="backward")

    with pytest.raises(ValueError, match="Unknown configuration keys"):
        OFDMConfig.from_dict({"nfft": 64, "typo_key": 123})

    with pytest.raises(ValueError, match="shorter than minimum expected"):
        # Truncated signal
        disassemble_frame(np.ones(50), nfft=64, cp_length=16, num_payload_symbols=2)

