"""
OFDM Transmitter Module.

This module implements:
- Fixed BPSK preamble generation across all 64 subcarriers.
- Frequency-domain payload assembly.
- Orthonormal IFFT (norm='ortho').
- Safe Cyclic Prefix (CP) insertion, handling cp_length=0 correctly without slicing bugs.
- Continuous frame assembly (Preamble + Payload symbols).

References:
- docs/specifications/ofdm_build_prompt.md (Section 2, 3, 5).
- docs/thesis/text/1_1.md (Section 1.2.2).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from ofdm.modulation import get_bits_per_symbol, modulate_bits


def generate_preamble(nfft: int = 64, seed: int = 42) -> np.ndarray:
    """Generate a deterministic fixed BPSK preamble in the frequency domain.

    The preamble has known, non-zero values (+1.0 or -1.0) on all Nfft bins,
    with unit energy E[|X_preamble[k]|^2] = 1.0. It is fixed and independent
    of the payload modulation scheme.

    Args:
        nfft: Number of subcarriers (default 64). Must be positive integer.
        seed: Deterministic seed for generating the fixed BPSK pattern.

    Returns:
        1D np.ndarray of complex128, shape (nfft,), all elements in {+1+0j, -1+0j}.
    """
    if not isinstance(nfft, int) or nfft <= 0:
        raise ValueError(f"nfft must be a positive integer, got {nfft}")

    rng = np.random.default_rng(seed)
    # Generate binary bits {0, 1}
    bits = rng.integers(0, 2, size=nfft, dtype=np.uint8)
    # Map to BPSK: 0 -> +1.0, 1 -> -1.0
    preamble_freq = modulate_bits(bits, "BPSK")
    return preamble_freq


def ofdm_modulate_symbol(
    freq_symbol: np.ndarray,
    cp_length: int,
    norm: str = "ortho",
) -> Tuple[np.ndarray, np.ndarray]:
    """Modulate a single OFDM frequency-domain symbol to the time domain with CP.

    Args:
        freq_symbol: 1D np.ndarray of complex numbers, shape (nfft,).
        cp_length: Cyclic prefix length in samples. Must be >= 0.
        norm: FFT normalization convention ('ortho' recommended).

    Returns:
        Tuple of:
        - symbol_with_cp: 1D np.ndarray of complex numbers, shape (cp_length + nfft,).
        - time_symbol: Useful time-domain symbol without CP, shape (nfft,).
    """
    freq_symbol = np.asarray(freq_symbol)
    if freq_symbol.ndim != 1:
        raise ValueError(f"Expected 1D frequency symbol, got shape {freq_symbol.shape}")
    if isinstance(cp_length, bool) or not isinstance(cp_length, int) or cp_length < 0:
        raise ValueError(f"cp_length must be a non-negative integer, got {cp_length}")
    if cp_length > len(freq_symbol):
        raise ValueError(
            f"cp_length ({cp_length}) cannot exceed symbol length nfft ({len(freq_symbol)})"
        )

    # Orthonormal IFFT
    time_symbol = np.fft.ifft(freq_symbol, norm=norm)

    # Safe cyclic prefix insertion
    if cp_length > 0:
        cp = time_symbol[-cp_length:]
        symbol_with_cp = np.concatenate([cp, time_symbol])
    else:
        # Avoid the python slice [-0:] bug which takes the whole array
        symbol_with_cp = time_symbol.copy()

    return symbol_with_cp, time_symbol


def assemble_frame(
    payload_symbols_freq: np.ndarray,
    preamble_freq: np.ndarray,
    cp_length: int,
    norm: str = "ortho",
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble a complete transmitted OFDM frame.

    Frame structure:
    - Symbol 0: Preamble with CP (duration: cp_length + nfft)
    - Symbol 1..N: Payload symbols with CP (each duration: cp_length + nfft)

    Total time samples: (1 + num_payload_symbols) * (cp_length + nfft).

    Args:
        payload_symbols_freq: 2D np.ndarray of complex numbers,
            shape (num_payload_symbols, nfft).
        preamble_freq: 1D np.ndarray of complex numbers, shape (nfft,).
        cp_length: Cyclic prefix length in samples (int >= 0).
        norm: FFT normalization mode ('ortho').

    Returns:
        Tuple of:
        - tx_signal: Full transmitted time-domain frame with CP,
          shape ((1 + num_payload_symbols) * (cp_length + nfft),).
        - tx_payload_time_no_cp: Concatenated useful payload time samples (no CP),
          shape (num_payload_symbols * nfft,). Useful for Branch A reference.
    """
    payload_symbols_freq = np.asarray(payload_symbols_freq)
    preamble_freq = np.asarray(preamble_freq)

    if payload_symbols_freq.ndim != 2:
        raise ValueError(f"Expected 2D payload symbols (num_symbols, nfft), got {payload_symbols_freq.shape}")
    num_symbols, nfft = payload_symbols_freq.shape

    if len(preamble_freq) != nfft:
        raise ValueError(f"Preamble length ({len(preamble_freq)}) does not match nfft ({nfft})")

    # Modulate preamble
    preamble_with_cp, _ = ofdm_modulate_symbol(preamble_freq, cp_length=cp_length, norm=norm)

    time_symbols_with_cp = [preamble_with_cp]
    payload_time_no_cp_list = []

    for sym_idx in range(num_symbols):
        sym_with_cp, sym_no_cp = ofdm_modulate_symbol(
            payload_symbols_freq[sym_idx], cp_length=cp_length, norm=norm
        )
        time_symbols_with_cp.append(sym_with_cp)
        payload_time_no_cp_list.append(sym_no_cp)

    tx_signal = np.concatenate(time_symbols_with_cp)
    tx_payload_time_no_cp = np.concatenate(payload_time_no_cp_list)

    return tx_signal, tx_payload_time_no_cp


def generate_tx_frame(
    mod_type: str,
    nfft: int = 64,
    cp_length: int = 16,
    num_payload_symbols: int = 2,
    rng: np.random.Generator | None = None,
    preamble_seed: int = 42,
    norm: str = "ortho",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a random OFDM frame ready for transmission.

    Args:
        mod_type: Modulation type ('QPSK', '16QAM', '64QAM').
        nfft: Number of subcarriers (default 64).
        cp_length: Cyclic prefix length (default 16).
        num_payload_symbols: Number of payload symbols (default 2).
        rng: Optional NumPy random Generator for bits generation.
        preamble_seed: Deterministic seed for preamble sequence.
        norm: FFT normalization ('ortho').

    Returns:
        Tuple of:
        - tx_signal: Full frame time signal, shape ((1 + num_payload_symbols) * (cp + nfft),).
        - tx_bits: Ground-truth transmitted bit array, shape (num_payload_symbols * nfft * bps,).
        - payload_symbols_freq: Frequency-domain payload symbols, shape (num_payload_symbols, nfft).
        - tx_payload_time_no_cp: Time-domain useful payload without CP, shape (num_payload_symbols * nfft,).
    """
    if rng is None:
        rng = np.random.default_rng()

    bps = get_bits_per_symbol(mod_type)
    total_data_symbols = num_payload_symbols * nfft
    total_bits = total_data_symbols * bps

    # Generate random equiprobable payload bits
    tx_bits = rng.integers(0, 2, size=total_bits, dtype=np.uint8)

    # Modulate bits to constellation symbols
    symbols_1d = modulate_bits(tx_bits, mod_type)
    payload_symbols_freq = symbols_1d.reshape(num_payload_symbols, nfft)

    # Generate preamble
    preamble_freq = generate_preamble(nfft, seed=preamble_seed)

    # Assemble frame
    tx_signal, tx_payload_time_no_cp = assemble_frame(
        payload_symbols_freq=payload_symbols_freq,
        preamble_freq=preamble_freq,
        cp_length=cp_length,
        norm=norm,
    )

    return tx_signal, tx_bits, payload_symbols_freq, tx_payload_time_no_cp

