"""
Digital Modulation and Demodulation Module.

This module provides bit-to-symbol mapping and demapping for:
- BPSK (1 bit/symbol, used for preamble)
- QPSK (2 bits/symbol)
- 16QAM (4 bits/symbol)
- 64QAM (6 bits/symbol)

Conventions & Standards:
- Constellations are normalized to unit theoretical average symbol energy E[|s|^2] = 1.0.
- Bit mappings follow standard Gray coding consistent with ETSI TS 138 211 (V17.7.0, Section 5.1).
- In QPSK, bit pair (b0, b1) maps to:
    I = (1 - 2*b0) / sqrt(2)
    Q = (1 - 2*b1) / sqrt(2)
    with constellation points at (+-1 +- 1j) / sqrt(2).
- In 16QAM, bit quadruplet (b0, b1, b2, b3) maps to:
    I = (1 - 2*b0) * (2 - (1 - 2*b2)) / sqrt(10)
    Q = (1 - 2*b1) * (2 - (1 - 2*b3)) / sqrt(10)
- In 64QAM, 6 bits (b0, b1, b2, b3, b4, b5) map to:
    I = (1 - 2*b0) * (4 - (1 - 2*b2) * (2 - (1 - 2*b4))) / sqrt(42)
    Q = (1 - 2*b1) * (4 - (1 - 2*b3) * (2 - (1 - 2*b5))) / sqrt(42)
- Fast ML hard slicing and minimum Euclidean distance demappers are provided.

References:
- ETSI TS 138 211 V17.7.0 (2024-04), Section 5.1 (Modulation mapper).
- docs/specifications/ofdm_build_prompt.md (Section 3, 5, 6).
- docs/thesis/text/1_2.md (Section 1.1.2, 1.1.3).
"""

from __future__ import annotations

import numpy as np
from typing import Dict


# Bits per symbol for each modulation scheme
BITS_PER_SYMBOL: Dict[str, int] = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4,
    "64QAM": 6,
}

# Theoretical normalization scale factors: 1 / sqrt(E_unnorm)
# BPSK: levels {-1, +1}, E = 1 -> scale = 1.0
# QPSK: levels {-1, +1} on I and Q, E = 1 + 1 = 2 -> scale = 1 / sqrt(2)
# 16QAM: levels {-3, -1, +1, +3} on I and Q, E_PAM4 = (1^2 + 3^2)/2 = 5, E_tot = 10 -> scale = 1 / sqrt(10)
# 64QAM: levels {-7, -5, -3, -1, +1, +3, +5, +7}, E_PAM8 = (1+9+25+49)/4 = 21, E_tot = 42 -> scale = 1 / sqrt(42)
SCALE_FACTORS: Dict[str, float] = {
    "BPSK": 1.0,
    "QPSK": 1.0 / np.sqrt(2.0),
    "16QAM": 1.0 / np.sqrt(10.0),
    "64QAM": 1.0 / np.sqrt(42.0),
}


def get_bits_per_symbol(mod_type: str) -> int:
    """Return number of bits per modulation symbol.

    Args:
        mod_type: Modulation name ('BPSK', 'QPSK', '16QAM', '64QAM').

    Returns:
        Integer number of bits per symbol.
    """
    if mod_type not in BITS_PER_SYMBOL:
        raise ValueError(f"Unknown modulation type '{mod_type}'. Available: {list(BITS_PER_SYMBOL.keys())}")
    return BITS_PER_SYMBOL[mod_type]


def get_constellation(mod_type: str) -> np.ndarray:
    """Generate all constellation points with theoretical unit average energy E[|s|^2] = 1.0.

    Symbols are ordered according to the integer bit index 0 to 2^b - 1.

    Args:
        mod_type: Modulation type ('BPSK', 'QPSK', '16QAM', '64QAM').

    Returns:
        1D np.ndarray of complex128, shape (2^b,), unit theoretical average energy.
    """
    bps = get_bits_per_symbol(mod_type)
    num_points = 1 << bps
    # Enumerate all bit patterns from 0 to 2^b - 1
    # Shape: (num_points, bps)
    bit_indices = np.arange(num_points, dtype=np.uint8)
    shifts = np.arange(bps - 1, -1, -1, dtype=np.uint8)
    bits_matrix = ((bit_indices[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return modulate_bits(bits_matrix.reshape(-1), mod_type)


def modulate_bits(bits: np.ndarray, mod_type: str) -> np.ndarray:
    """Map binary bit array to complex modulation symbols with E[|s|^2] = 1.0.

    Args:
        bits: 1D np.ndarray of integers (0 or 1), shape (N_bits,).
              Length must be an exact multiple of bits_per_symbol.
        mod_type: Modulation scheme ('BPSK', 'QPSK', '16QAM', '64QAM').

    Returns:
        1D np.ndarray of complex128, shape (N_bits // bps,).

    Raises:
        ValueError: If bits length is not a multiple of bits_per_symbol or contains invalid values.
    """
    bps = get_bits_per_symbol(mod_type)
    bits = np.asarray(bits)

    if bits.ndim != 1:
        raise ValueError(f"Expected 1D bit array, got shape {bits.shape}")
    if len(bits) % bps != 0:
        raise ValueError(
            f"Bit length {len(bits)} is not a multiple of {bps} bits/symbol for {mod_type}"
        )
    if np.issubdtype(bits.dtype, np.complexfloating):
        raise ValueError("Bit array cannot be complex-valued")
    if np.issubdtype(bits.dtype, np.floating) and not np.all(np.isfinite(bits)):
        raise ValueError("Bit array contains non-finite values (NaN or Inf)")
    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Bit array must contain only binary values 0 and 1")

    b = bits.reshape(-1, bps)
    scale = SCALE_FACTORS[mod_type]

    if mod_type == "BPSK":
        # ETSI TS 138 211 Section 5.1.2: d(i) = (1 - 2*b(i)) / sqrt(2) or Real BPSK: 1 - 2*b(i)
        # Using real BPSK: 0 -> +1.0, 1 -> -1.0
        I = (1.0 - 2.0 * b[:, 0]).astype(np.float64)
        Q = np.zeros_like(I)
        return (I + 1j * Q).astype(np.complex128)

    elif mod_type == "QPSK":
        # ETSI TS 138 211 Section 5.1.3:
        # I = (1 - 2*b0) / sqrt(2), Q = (1 - 2*b1) / sqrt(2)
        I = (1.0 - 2.0 * b[:, 0]).astype(np.float64)
        Q = (1.0 - 2.0 * b[:, 1]).astype(np.float64)
        return ((I + 1j * Q) * scale).astype(np.complex128)

    elif mod_type == "16QAM":
        # ETSI TS 138 211 Section 5.1.4:
        # I = (1 - 2*b0) * (2 - (1 - 2*b2)) / sqrt(10)
        # Q = (1 - 2*b1) * (2 - (1 - 2*b3)) / sqrt(10)
        b0 = b[:, 0].astype(np.float64)
        b1 = b[:, 1].astype(np.float64)
        b2 = b[:, 2].astype(np.float64)
        b3 = b[:, 3].astype(np.float64)

        I = (1.0 - 2.0 * b0) * (2.0 - (1.0 - 2.0 * b2))
        Q = (1.0 - 2.0 * b1) * (2.0 - (1.0 - 2.0 * b3))
        return ((I + 1j * Q) * scale).astype(np.complex128)

    elif mod_type == "64QAM":
        # ETSI TS 138 211 Section 5.1.5:
        # I = (1 - 2*b0) * (4 - (1 - 2*b2) * (2 - (1 - 2*b4))) / sqrt(42)
        # Q = (1 - 2*b1) * (4 - (1 - 2*b3) * (2 - (1 - 2*b5))) / sqrt(42)
        b0 = b[:, 0].astype(np.float64)
        b1 = b[:, 1].astype(np.float64)
        b2 = b[:, 2].astype(np.float64)
        b3 = b[:, 3].astype(np.float64)
        b4 = b[:, 4].astype(np.float64)
        b5 = b[:, 5].astype(np.float64)

        I = (1.0 - 2.0 * b0) * (4.0 - (1.0 - 2.0 * b2) * (2.0 - (1.0 - 2.0 * b4)))
        Q = (1.0 - 2.0 * b1) * (4.0 - (1.0 - 2.0 * b3) * (2.0 - (1.0 - 2.0 * b5)))
        return ((I + 1j * Q) * scale).astype(np.complex128)

    else:
        raise ValueError(f"Unhandled modulation type '{mod_type}'")


def demodulate_symbols(symbols: np.ndarray, mod_type: str) -> np.ndarray:
    """Hard-decision slicing demapper for square QAM/PSK constellations.

    Vectorized O(1) decision per symbol based on decision boundaries.

    Args:
        symbols: 1D np.ndarray of complex numbers, shape (N_symbols,).
        mod_type: Modulation scheme ('BPSK', 'QPSK', '16QAM', '64QAM').

    Returns:
        1D np.ndarray of uint8 bits (0 or 1), shape (N_symbols * bps,).
    """
    symbols = np.asarray(symbols)
    if symbols.ndim != 1:
        raise ValueError(f"Expected 1D symbol array, got shape {symbols.shape}")

    scale = SCALE_FACTORS[mod_type]
    # Unscale received symbols to natural integer PAM grid
    unscaled = symbols / scale
    I = unscaled.real
    Q = unscaled.imag

    if mod_type == "BPSK":
        # Real BPSK: 0 -> +1, 1 -> -1
        b0 = (I < 0.0).astype(np.uint8)
        return b0

    elif mod_type == "QPSK":
        # I = 1 - 2*b0 -> b0 = 0 if I > 0 else 1
        # Q = 1 - 2*b1 -> b1 = 0 if Q > 0 else 1
        b0 = (I < 0.0).astype(np.uint8)
        b1 = (Q < 0.0).astype(np.uint8)
        return np.stack([b0, b1], axis=-1).reshape(-1)

    elif mod_type == "16QAM":
        # Unscaled levels: {-3, -1, +1, +3}
        # Boundaries: -2, 0, +2
        # b0, b1 (MSBs): sign check (< 0)
        # b2, b3: outer levels (|x| > 2)
        b0 = (I < 0.0).astype(np.uint8)
        b2 = (np.abs(I) > 2.0).astype(np.uint8)
        b1 = (Q < 0.0).astype(np.uint8)
        b3 = (np.abs(Q) > 2.0).astype(np.uint8)
        return np.stack([b0, b1, b2, b3], axis=-1).reshape(-1)

    elif mod_type == "64QAM":
        # Unscaled levels: {-7, -5, -3, -1, +1, +3, +5, +7}
        # Boundaries: -6, -4, -2, 0, +2, +4, +6
        # b0 (MSB): sign check (< 0)
        # b2: outer group (|x| > 4) -> levels 5, 7 vs 1, 3
        # b4: extreme values in each group: |x| in (0, 2) [level 1] or |x| > 6 [level 7]
        abs_I = np.abs(I)
        b0 = (I < 0.0).astype(np.uint8)
        b2 = (abs_I > 4.0).astype(np.uint8)
        b4 = ((abs_I < 2.0) | (abs_I > 6.0)).astype(np.uint8)

        abs_Q = np.abs(Q)
        b1 = (Q < 0.0).astype(np.uint8)
        b3 = (abs_Q > 4.0).astype(np.uint8)
        b5 = ((abs_Q < 2.0) | (abs_Q > 6.0)).astype(np.uint8)

        return np.stack([b0, b1, b2, b3, b4, b5], axis=-1).reshape(-1)

    else:
        raise ValueError(f"Unhandled modulation type '{mod_type}'")


def demodulate_symbols_ml(symbols: np.ndarray, mod_type: str) -> np.ndarray:
    """Minimum Euclidean Distance (ML) demapper for arbitrary constellations.

    Used as an authoritative reference to verify slicing demapper.

    Args:
        symbols: 1D np.ndarray of complex numbers, shape (N_symbols,).
        mod_type: Modulation scheme ('BPSK', 'QPSK', '16QAM', '64QAM').

    Returns:
        1D np.ndarray of uint8 bits (0 or 1), shape (N_symbols * bps,).
    """
    bps = get_bits_per_symbol(mod_type)
    constellation = get_constellation(mod_type)  # shape (2^bps,)

    # Compute Euclidean distance |y - c|^2: shape (N_symbols, 2^bps)
    # y[:, None] - c[None, :]
    diff = symbols[:, None] - constellation[None, :]
    dist_sq = np.real(diff * np.conj(diff))
    nearest_idx = np.argmin(dist_sq, axis=-1)  # shape (N_symbols,)

    shifts = np.arange(bps - 1, -1, -1, dtype=np.uint8)
    bits_matrix = ((nearest_idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return bits_matrix.reshape(-1)


def calculate_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Calculate Bit Error Rate (BER) between transmitted and received bits.

    Args:
        tx_bits: Ground-truth transmitted bits (1D array).
        rx_bits: Received / estimated bits (1D array).

    Returns:
        BER as a float between 0.0 and 1.0.
    """
    tx_bits = np.asarray(tx_bits)
    rx_bits = np.asarray(rx_bits)
    if len(tx_bits) == 0:
        return 0.0
    if len(tx_bits) != len(rx_bits):
        raise ValueError(f"Bit arrays must have equal length: tx={len(tx_bits)}, rx={len(rx_bits)}")
    return float(np.mean(tx_bits != rx_bits))


def calculate_evm(tx_symbols: np.ndarray, rx_symbols: np.ndarray) -> float:
    """Calculate Error Vector Magnitude (EVM RMS).

    EVM_RMS = sqrt( mean(|rx - tx|^2) / mean(|tx|^2) )

    Args:
        tx_symbols: Transmitted ideal symbols.
        rx_symbols: Received / equalized symbols.

    Returns:
        EVM RMS value as float.
    """
    tx_symbols = np.asarray(tx_symbols)
    rx_symbols = np.asarray(rx_symbols)
    error = rx_symbols - tx_symbols
    p_err = np.mean(np.abs(error) ** 2)
    p_ref = np.mean(np.abs(tx_symbols) ** 2)
    if p_ref < 1e-12:
        return float(np.sqrt(p_err))
    return float(np.sqrt(p_err / p_ref))

