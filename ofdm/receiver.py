"""
OFDM Receiver Module.

This module implements:
- Frame disassembly and safe CP removal.
- Orthonormal FFT (norm='ortho').
- Least-Squares (LS) channel estimation purely from the received preamble.
- Regularized Zero-Forcing (ZF) channel equalization without true channel/label leakage.
- Oracle diagnostics (H_true calculation, NMSE, EVM, BER).

References:
- docs/specifications/ofdm_build_prompt.md (Section 3, 4, 5, 6).
- docs/thesis/text/1_1.md (Section 1.2.2, 1.2.4).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


def disassemble_frame(
    rx_signal: np.ndarray,
    nfft: int = 64,
    cp_length: int = 16,
    num_payload_symbols: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Disassemble received time-domain signal and discard Cyclic Prefix.

    Assumes ideal time synchronization (starts at sample 0).
    Extracts the useful duration of the preamble and all payload symbols.

    Args:
        rx_signal: Received time-domain samples, length >= (1 + num_payload_symbols) * (cp_length + nfft).
        nfft: Number of subcarriers (useful samples per symbol).
        cp_length: Cyclic prefix length.
        num_payload_symbols: Number of payload symbols in frame.

    Returns:
        Tuple of:
        - preamble_time: Useful time-domain preamble samples, shape (nfft,).
        - payload_time_symbols: Useful time-domain payload symbols, shape (num_payload_symbols, nfft).
    """
    rx_signal = np.asarray(rx_signal)
    sym_len = cp_length + nfft
    expected_min_len = (1 + num_payload_symbols) * sym_len

    if len(rx_signal) < expected_min_len:
        raise ValueError(
            f"Received signal length {len(rx_signal)} is shorter than minimum expected {expected_min_len}"
        )

    # Discard CP for symbol 0 (preamble)
    preamble_start = cp_length
    preamble_end = sym_len
    preamble_time = rx_signal[preamble_start:preamble_end].copy()

    # Discard CP for payload symbols
    payload_list = []
    for i in range(1, 1 + num_payload_symbols):
        sym_start = i * sym_len + cp_length
        sym_end = (i + 1) * sym_len
        payload_list.append(rx_signal[sym_start:sym_end])

    payload_time_symbols = np.stack(payload_list, axis=0)  # shape (num_payload_symbols, nfft)

    return preamble_time, payload_time_symbols


def ofdm_demodulate(time_symbols: np.ndarray, norm: str = "ortho") -> np.ndarray:
    """Demodulate time-domain OFDM symbols to frequency-domain subcarrier values via FFT.

    Args:
        time_symbols: 1D or 2D np.ndarray of complex time-domain samples, shape (..., nfft).
        norm: FFT normalization convention ('ortho' recommended).

    Returns:
        Frequency-domain symbols of matching shape (..., nfft).
    """
    time_symbols = np.asarray(time_symbols)
    return np.fft.fft(time_symbols, norm=norm, axis=-1)


def estimate_channel_ls(
    y_preamble_freq: np.ndarray,
    x_preamble_freq: np.ndarray,
) -> np.ndarray:
    """Estimate channel frequency response using Least Squares (LS) on known preamble.

    H_hat[k] = Y_preamble[k] / X_preamble[k].

    This function does NOT use true channel, payload bits, or modulation labels.

    Args:
        y_preamble_freq: Received frequency-domain preamble symbols, shape (nfft,).
        x_preamble_freq: Transmitted known BPSK preamble symbols, shape (nfft,).

    Returns:
        H_hat: Estimated channel frequency response, shape (nfft,).
    """
    y_preamble_freq = np.asarray(y_preamble_freq)
    x_preamble_freq = np.asarray(x_preamble_freq)

    if y_preamble_freq.shape != x_preamble_freq.shape:
        raise ValueError(
            f"Shape mismatch: y_preamble={y_preamble_freq.shape}, x_preamble={x_preamble_freq.shape}"
        )

    # Since preamble is non-zero on all bins (+-1), division is strictly well-conditioned
    h_hat = y_preamble_freq / x_preamble_freq
    return h_hat


def equalize_zf(
    y_payload_freq: np.ndarray,
    h_hat: np.ndarray,
    zf_epsilon: float = 1e-6,
) -> np.ndarray:
    """Equalize payload frequency symbols using regularized Zero-Forcing (ZF).

    X_hat[k] = Y[k] * (H_hat*[k] / (|H_hat[k]|^2 + epsilon)).

    Regularization with zf_epsilon prevents catastrophic noise enhancement
    in deep spectral fades.

    Args:
        y_payload_freq: Received frequency-domain payload symbols, shape (num_symbols, nfft).
        h_hat: Estimated channel frequency response, shape (nfft,).
        zf_epsilon: Small positive regularization parameter (default 1e-6).

    Returns:
        Equalized frequency symbols X_hat, shape (num_symbols, nfft).
    """
    y_payload_freq = np.asarray(y_payload_freq)
    h_hat = np.asarray(h_hat)

    # Compute regularized inverse filter: H* / (|H|^2 + eps)
    # Shape of h_hat is (nfft,), broadcasts along the last axis of y_payload_freq
    h_conj = np.conj(h_hat)
    h_power = np.real(h_hat * h_conj)
    equalizer_weight = h_conj / (h_power + zf_epsilon)

    # Apply equalizer
    x_hat = y_payload_freq * equalizer_weight[None, :]
    return x_hat


def compute_true_channel_response(h_taps: np.ndarray, nfft: int = 64) -> np.ndarray:
    """Compute exact physical channel frequency response H[k] from discrete FIR taps.

    CRITICAL DSP NOTE:
    When using orthonormal FFT/IFFT (norm='ortho') for OFDM data:
    DFT_ortho(x * h) = DFT_ortho(x) * DFT_unnorm(h).
    Therefore, the true channel frequency response H[k] that satisfies
    Y[k] = H[k] * X[k] is the UNNORMALIZED DFT of h zero-padded to Nfft!

    Args:
        h_taps: Channel impulse response taps, shape (num_taps,).
        nfft: FFT size (default 64).

    Returns:
        True channel frequency response H_true, shape (nfft,).
    """
    h_taps = np.asarray(h_taps)
    # Unnormalized FFT of zero-padded impulse response
    return np.fft.fft(h_taps, n=nfft)


def compute_channel_nmse(h_hat: np.ndarray, h_true: np.ndarray) -> float:
    """Compute Normalized Mean Squared Error (NMSE) of channel estimation.

    NMSE = sum(|H_hat - H_true|^2) / sum(|H_true|^2).

    Args:
        h_hat: Estimated channel response.
        h_true: Ground-truth channel response.

    Returns:
        NMSE as float.
    """
    h_hat = np.asarray(h_hat)
    h_true = np.asarray(h_true)
    err = np.sum(np.abs(h_hat - h_true) ** 2)
    p_true = np.sum(np.abs(h_true) ** 2)
    if p_true < 1e-12:
        return float(err)
    return float(err / p_true)


def process_rx_frame(
    rx_signal: np.ndarray,
    known_preamble_freq: np.ndarray,
    nfft: int = 64,
    cp_length: int = 16,
    num_payload_symbols: int = 2,
    zf_epsilon: float = 1e-6,
    norm: str = "ortho",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complete receiver processing pipeline for a single frame.

    Extracts the three observation branches A, B, and C:
    - Branch A: Time-domain useful payload samples after CP removal, before FFT.
      Shape: (num_payload_symbols * nfft,) = (128,) complex.
    - Branch B: Frequency-domain symbols after FFT, before equalization.
      Shape: (num_payload_symbols * nfft,) = (128,) complex.
    - Branch C: Frequency-domain symbols after LS estimation & regularized ZF equalization.
      Shape: (num_payload_symbols * nfft,) = (128,) complex.

    Returns:
        Tuple of:
        - raw_A: Branch A raw 1D complex array, length L=128.
        - raw_B: Branch B raw 1D complex array, length L=128.
        - raw_C: Branch C raw 1D complex array, length L=128.
        - h_hat: Estimated channel response, shape (nfft,).
    """
    # 1. Disassemble frame and discard CP
    preamble_time, payload_time_symbols = disassemble_frame(
        rx_signal=rx_signal,
        nfft=nfft,
        cp_length=cp_length,
        num_payload_symbols=num_payload_symbols,
    )

    # Branch A: time-domain payload samples
    raw_A = payload_time_symbols.reshape(-1)

    # 2. FFT on preamble and payload
    y_preamble_freq = ofdm_demodulate(preamble_time, norm=norm)
    y_payload_freq = ofdm_demodulate(payload_time_symbols, norm=norm)

    # Branch B: frequency-domain payload before equalization
    raw_B = y_payload_freq.reshape(-1)

    # 3. Channel estimation from preamble
    h_hat = estimate_channel_ls(
        y_preamble_freq=y_preamble_freq,
        x_preamble_freq=known_preamble_freq,
    )

    # 4. Equalization for Branch C
    c_equalized_symbols = equalize_zf(
        y_payload_freq=y_payload_freq,
        h_hat=h_hat,
        zf_epsilon=zf_epsilon,
    )
    raw_C = c_equalized_symbols.reshape(-1)

    return raw_A, raw_B, raw_C, h_hat

