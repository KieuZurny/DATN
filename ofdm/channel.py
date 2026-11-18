"""
OFDM Channel Module.

This module provides:
- Rayleigh multipath FIR channel generation with uniform PDP and block fading.
- AWGN noise addition with rigorous complex power definition and complex64/complex128 support.
- Verification of nominal vs measured SNR.

References:
- docs/specifications/ofdm_build_prompt.md (Section 3, 5, 6).
- docs/reviews/ofdm_code_review.md (awgn complex64 bug and SISOFlatChannel limitations).
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Tuple


def generate_rayleigh_taps(
    num_taps: int = 8,
    pdp: str = "uniform",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate FIR channel impulse response taps for Rayleigh fading.

    Each tap h[l] is complex Gaussian: h[l] ~ CN(0, sigma_l^2).
    For uniform PDP: sigma_l^2 = 1.0 / num_taps.
    Expected total power: E[sum(|h[l]|^2)] = 1.0.
    Individual realizations are NOT forced to have identical instantaneous power,
    faithfully preserving natural fading variance across frames.

    Args:
        num_taps: Number of discrete multipath taps (default 8).
        pdp: Power delay profile type (default 'uniform').
        rng: Optional NumPy random Generator.

    Returns:
        1D np.ndarray of complex128, shape (num_taps,).
    """
    if rng is None:
        rng = np.random.default_rng()

    if not isinstance(num_taps, int) or num_taps <= 0:
        raise ValueError(f"num_taps must be a positive integer, got {num_taps}")

    if pdp == "uniform":
        # Variance per tap is 1.0 / num_taps
        # Real and imaginary components each have variance (1.0 / (2 * num_taps))
        std_per_dim = np.sqrt(1.0 / (2.0 * num_taps))
        u = rng.standard_normal(num_taps)
        v = rng.standard_normal(num_taps)
        h = (u + 1j * v) * std_per_dim
        return h.astype(np.complex128)
    else:
        raise ValueError(f"Unsupported PDP type '{pdp}'. Currently only 'uniform' is supported.")


def add_awgn_noise(
    signal: np.ndarray,
    snr_db: float,
    reference_tx_power: float = 1.0,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Add Additive White Gaussian Noise (AWGN) to a complex or real signal.

    Noise is defined with respect to a fixed reference transmitter power:
    SNR = P_tx / sigma_w^2, hence sigma_w^2 = P_tx / 10^(snr_db / 10).
    For complex signals:
    w = sqrt(sigma_w^2 / 2) * (u + 1j * v), where u, v ~ N(0, 1) are independent.

    Avoids CommPy's isinstance(x[0], complex) bug by inspecting signal.dtype.

    Args:
        signal: Input 1D signal (np.complex64, np.complex128, or float).
        snr_db: Nominal Signal-to-Noise Ratio in dB.
        reference_tx_power: Reference transmit power (default 1.0 for normalized OFDM).
        rng: Optional NumPy random Generator.

    Returns:
        Tuple of:
        - noisy_signal: Signal with noise added, matching input dtype.
        - noise: The added noise array.
        - snr_measured_db: Actually measured SNR in dB over the given sample:
          10 * log10( mean(|signal|^2) / mean(|noise|^2) ).
    """
    if rng is None:
        rng = np.random.default_rng()

    signal = np.asarray(signal)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_variance = reference_tx_power / snr_linear

    # Check complex dtype safely via numpy type system
    is_complex = np.issubdtype(signal.dtype, np.complexfloating)

    if is_complex:
        sigma_dim = np.sqrt(noise_variance / 2.0)
        u = rng.standard_normal(len(signal))
        v = rng.standard_normal(len(signal))
        noise = (u + 1j * v) * sigma_dim
        if signal.dtype == np.complex64:
            noise = noise.astype(np.complex64)
        else:
            noise = noise.astype(np.complex128)
    else:
        sigma = np.sqrt(noise_variance)
        noise = rng.standard_normal(len(signal)) * sigma
        if signal.dtype == np.float32:
            noise = noise.astype(np.float32)
        else:
            noise = noise.astype(np.float64)

    noisy_signal = signal + noise

    # Calculate actual measured power and SNR
    p_sig = np.mean(np.abs(signal) ** 2)
    p_noise = np.mean(np.abs(noise) ** 2)
    if p_noise > 0.0 and p_sig > 0.0:
        snr_measured_db = float(10.0 * np.log10(p_sig / p_noise))
    else:
        snr_measured_db = float("inf") if p_noise == 0.0 else float("-inf")

    return noisy_signal, noise, snr_measured_db


def apply_channel(
    tx_signal: np.ndarray,
    channel_type: str = "awgn",
    snr_db: float = 20.0,
    num_taps: int = 8,
    pdp: str = "uniform",
    chan_rng: np.random.Generator | None = None,
    noise_rng: np.random.Generator | None = None,
    reference_tx_power: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Propagate a transmitted frame through the specified wireless channel.

    For 'rayleigh':
    - Generates 8-tap FIR filter h.
    - Convolves continuously over the entire frame (linear convolution).
    - Adds complex AWGN according to fixed transmitter power reference.

    For 'awgn':
    - Ideal single path h = [1.0 + 0j].
    - Adds complex AWGN directly.

    Args:
        tx_signal: Time-domain transmit frame, shape (N_samples,).
        channel_type: 'awgn' or 'rayleigh'.
        snr_db: Signal-to-Noise Ratio in dB.
        num_taps: Number of FIR taps for multipath (default 8).
        pdp: Power delay profile (default 'uniform').
        chan_rng: Independent RNG for channel generation.
        noise_rng: Independent RNG for noise generation.
        reference_tx_power: Nominal transmit power for noise scaling (default 1.0).

    Returns:
        Tuple of:
        - rx_signal: Received noisy signal after channel filtering.
        - h_taps: Channel impulse response taps h, shape (num_taps,) or (1,).
        - channel_info: Dictionary containing diagnostic metadata:
            - 'channel_type': str
            - 'snr_nominal_db': float
            - 'snr_measured_db': float
            - 'noise_variance': float
            - 'instantaneous_channel_power': float
    """
    tx_signal = np.asarray(tx_signal)

    if channel_type == "awgn":
        h_taps = np.array([1.0 + 0.0j], dtype=np.complex128)
        filtered_signal = tx_signal.copy()

    elif channel_type == "rayleigh":
        h_taps = generate_rayleigh_taps(num_taps=num_taps, pdp=pdp, rng=chan_rng)
        # Linear convolution across the continuous frame
        filtered_signal = np.convolve(tx_signal, h_taps)

    else:
        raise ValueError(f"Unknown channel_type '{channel_type}'. Available: ['awgn', 'rayleigh']")

    # Add AWGN noise based on fixed transmit reference power
    rx_signal, noise, snr_measured_db = add_awgn_noise(
        signal=filtered_signal,
        snr_db=snr_db,
        reference_tx_power=reference_tx_power,
        rng=noise_rng,
    )

    h_power = float(np.sum(np.abs(h_taps) ** 2))
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_variance = reference_tx_power / snr_linear

    channel_info = {
        "channel_type": channel_type,
        "snr_nominal_db": float(snr_db),
        "snr_measured_db": float(snr_measured_db),
        "noise_variance": float(noise_variance),
        "instantaneous_channel_power": float(h_power),
    }

    return rx_signal, h_taps, channel_info

