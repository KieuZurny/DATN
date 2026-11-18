"""
Unit Tests for Modulation and Demodulation.

Covers:
- Requirement 6.a: Mapping/demapping exactness for all constellation points.
- Theoretical symbol energy E[|s|^2] = 1.0.
- Slicing vs ML equivalence.
- Bit mapping rules and error handling.
"""

import numpy as np
import pytest

from ofdm.modulation import (
    calculate_ber,
    calculate_evm,
    demodulate_symbols,
    demodulate_symbols_ml,
    get_bits_per_symbol,
    get_constellation,
    modulate_bits,
)


@pytest.mark.parametrize("mod_type", ["BPSK", "QPSK", "16QAM", "64QAM"])
def test_constellation_theoretical_energy(mod_type: str):
    """Test that every constellation has EXACT theoretical average energy E[|s|^2] = 1.0."""
    constellation = get_constellation(mod_type)
    bps = get_bits_per_symbol(mod_type)
    assert len(constellation) == (1 << bps)

    avg_energy = np.mean(np.abs(constellation) ** 2)
    assert np.isclose(avg_energy, 1.0, atol=1e-12), (
        f"{mod_type} constellation average energy is {avg_energy}, expected 1.0"
    )


@pytest.mark.parametrize("mod_type", ["BPSK", "QPSK", "16QAM", "64QAM"])
def test_all_constellation_points_roundtrip(mod_type: str):
    """Test requirement 6.a: Exact mapping and demapping of EVERY point in the constellation."""
    bps = get_bits_per_symbol(mod_type)
    num_points = 1 << bps

    # Generate all possible bit patterns
    bit_indices = np.arange(num_points, dtype=np.uint8)
    shifts = np.arange(bps - 1, -1, -1, dtype=np.uint8)
    all_bits = ((bit_indices[:, None] >> shifts[None, :]) & 1).astype(np.uint8).reshape(-1)

    symbols = modulate_bits(all_bits, mod_type)
    assert len(symbols) == num_points

    # Demodulate with fast slicing
    demod_bits_slicing = demodulate_symbols(symbols, mod_type)
    np.testing.assert_array_equal(
        demod_bits_slicing,
        all_bits,
        err_msg=f"Slicing demapper failed to recover all bits for {mod_type}",
    )

    # Demodulate with ML demapper (authoritative reference)
    demod_bits_ml = demodulate_symbols_ml(symbols, mod_type)
    np.testing.assert_array_equal(
        demod_bits_ml,
        all_bits,
        err_msg=f"ML demapper failed to recover all bits for {mod_type}",
    )

    # Slicing and ML must be 100% identical
    np.testing.assert_array_equal(demod_bits_slicing, demod_bits_ml)


def test_qpsk_exact_points():
    """Verify exact QPSK points and phases match ETSI TS 138 211 Section 5.1.3."""
    # 00 -> (+1 + 1j)/sqrt(2)
    # 01 -> (+1 - 1j)/sqrt(2)
    # 10 -> (-1 + 1j)/sqrt(2)
    # 11 -> (-1 - 1j)/sqrt(2)
    bits = np.array([0, 0, 0, 1, 1, 0, 1, 1], dtype=np.uint8)
    symbols = modulate_bits(bits, "QPSK")
    scale = 1.0 / np.sqrt(2.0)
    expected = np.array([
        (1.0 + 1.0j) * scale,
        (1.0 - 1.0j) * scale,
        (-1.0 + 1.0j) * scale,
        (-1.0 - 1.0j) * scale,
    ])
    np.testing.assert_allclose(symbols, expected, atol=1e-14)


def test_invalid_bit_length_raises():
    """Verify that bit arrays not divisible by bits_per_symbol raise ValueError."""
    with pytest.raises(ValueError, match="not a multiple"):
        modulate_bits(np.array([1, 0, 1], dtype=np.uint8), "16QAM")


@pytest.mark.parametrize(
    "bad_bits",
    [
        np.array([0, 2]),
        np.array([-1, 1]),
        np.array([0.0, np.nan]),
        np.array([0.5, 0.5]),
    ],
)
def test_non_binary_bits_rejected(bad_bits):
    """Regression test: modulate_bits must reject values outside {0, 1}."""
    with pytest.raises(ValueError, match="(binary values|non-finite)"):
        modulate_bits(bad_bits, "QPSK")


def test_ber_and_evm_metrics():
    """Verify BER and EVM calculation utilities."""
    tx_bits = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
    rx_bits = np.array([0, 1, 0, 0, 1, 0, 1, 1], dtype=np.uint8)  # 2 errors out of 8
    ber = calculate_ber(tx_bits, rx_bits)
    assert np.isclose(ber, 2.0 / 8.0)

    # EVM of identical signals is 0
    syms = np.array([1.0 + 1.0j, -1.0 + 0.5j])
    evm_zero = calculate_evm(syms, syms)
    assert np.isclose(evm_zero, 0.0)

    # Perturbed symbols
    perturbed = syms + 0.01 * (1.0 + 0.0j)
    evm_val = calculate_evm(syms, perturbed)
    assert evm_val > 0.0

