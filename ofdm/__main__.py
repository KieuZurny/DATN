"""
Command-Line Interface for OFDM Simulation.

Usage:
    python -m ofdm demo        # Run small demo and generate diagnostic figures
    python -m ofdm validate    # Run automated physics & pipeline validation checks
    python -m ofdm generate    # Generate baseline dataset (default: small verification set)

References:
- docs/specifications/ofdm_build_prompt.md (Section 2, 6, 7).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import uuid

from ofdm.project_paths import DATA_DIR, OFDM_OUTPUTS_DIR, REPO_ROOT, resolve_project_path

# Ensure matplotlib uses local writable cache directory
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".tmp" / "matplotlib"))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ofdm.config import OFDMConfig
from ofdm.modulation import (
    calculate_ber,
    calculate_evm,
    get_constellation,
)
from ofdm.dataset import generate_dataset, simulate_single_frame


def run_demo(config: OFDMConfig, output_dir: str = str(OFDM_OUTPUTS_DIR / "demo")) -> None:
    """Run a small demo and generate diagnostic figures.

    Produces:
    1. demo_waveform_A.png: Time-domain I/Q waveforms of Branch A.
    2. demo_constellation_BC.png: Constellation scattering of Branch B vs Branch C.
    3. demo_performance_curves.png: BER and Channel NMSE vs SNR.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"=== Running OFDM Baseline Demo (Seed={config.seed}) ===")
    print(f"Output directory for figures: {out_path.resolve()}\n")

    seed_seq = np.random.SeedSequence(config.seed)
    bit_seed, chan_seed, noise_seed, _ = seed_seq.spawn(4)
    bit_rng = np.random.default_rng(bit_seed)
    chan_rng = np.random.default_rng(chan_seed)
    noise_rng = np.random.default_rng(noise_seed)

    # 1. Generate one frame for selected modulation at SNR=15 dB to visualize A, B, C
    demo_mod = "16QAM" if "16QAM" in config.modulations else config.modulations[0]
    demo_chan = "rayleigh" if "rayleigh" in config.channel_types else config.channel_types[0]
    demo_res = simulate_single_frame(
        mod_type=demo_mod,
        channel_type=demo_chan,
        snr_db=15.0,
        frame_id=1,
        config=config,
        bit_rng=bit_rng,
        chan_rng=chan_rng,
        noise_rng=noise_rng,
    )

    # Figure 1: Waveform of Branch A
    tensor_A = demo_res["A"]  # shape (2, L)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(tensor_A[0, :], label="In-phase (I)", color="royalblue", lw=1.5)
    ax1.set_ylabel("Normalized I")
    ax1.set_title(f"Branch A: Time-Domain Payload Waveform ({demo_mod}, {demo_chan}, SNR=15 dB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    ax2.plot(tensor_A[1, :], label="Quadrature (Q)", color="crimson", lw=1.5)
    ax2.set_xlabel(f"Sample index n (L={config.payload_window_length})")
    ax2.set_ylabel("Normalized Q")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig1_path = out_path / "demo_waveform_A.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    print(f"[1/3] Saved Branch A waveform plot -> {fig1_path}")

    # Figure 2: Constellation Comparison (Branch B vs Branch C)
    raw_B = demo_res["raw_B"]
    raw_C = demo_res["raw_C"]
    const_ref = get_constellation(demo_mod)

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(12, 5))

    ax_b.scatter(raw_B.real, raw_B.imag, color="darkorange", alpha=0.75, s=30, label="Branch B (Post-FFT)")
    ax_b.scatter(const_ref.real, const_ref.imag, color="black", marker="+", s=80, lw=2, label="Reference")
    ax_b.set_title("Branch B: After FFT, Before Equalization\n(Distorted by Channel H[k])")
    ax_b.set_xlabel("In-phase (I)")
    ax_b.set_ylabel("Quadrature (Q)")
    ax_b.grid(True, alpha=0.3)
    ax_b.axis("equal")
    ax_b.legend(loc="upper right")

    ax_c.scatter(raw_C.real, raw_C.imag, color="forestgreen", alpha=0.75, s=30, label="Branch C (Equalized)")
    ax_c.scatter(const_ref.real, const_ref.imag, color="black", marker="+", s=80, lw=2, label="Reference")
    ax_c.set_title("Branch C: After LS Estimation & Regularized ZF\n(Constellation Restored)")
    ax_c.set_xlabel("In-phase (I)")
    ax_c.set_ylabel("Quadrature (Q)")
    ax_c.grid(True, alpha=0.3)
    ax_c.axis("equal")
    ax_c.legend(loc="upper right")

    fig.tight_layout()
    fig2_path = out_path / "demo_constellation_BC.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)
    print(f"[2/3] Saved Constellation B vs C plot -> {fig2_path}")

    # Figure 3: Performance curves across SNR (BER and NMSE)
    print("\n--- Evaluating BER and Channel NMSE vs SNR (Demo Sample) ---")
    snr_eval_list = [0.0, 5.0, 10.0, 15.0, 20.0]
    num_frames_eval = 25

    ber_results = {mod: [] for mod in config.modulations}
    nmse_results = []

    for snr_val in snr_eval_list:
        nmse_snr = []
        for mod in config.modulations:
            bers = []
            for f_idx in range(num_frames_eval):
                r = simulate_single_frame(
                    mod_type=mod,
                    channel_type=demo_chan,
                    snr_db=snr_val,
                    frame_id=f_idx,
                    config=config,
                    bit_rng=bit_rng,
                    chan_rng=chan_rng,
                    noise_rng=noise_rng,
                )
                bers.append(r["meta"]["ber_C"])
                nmse_snr.append(r["meta"]["channel_nmse"])
            ber_results[mod].append(float(np.mean(bers)))
        nmse_results.append(float(np.mean(nmse_snr)))
        ber_summary = ", ".join(f"{mod}: {ber_results[mod][-1]:.4f}" for mod in config.modulations)
        print(f"  SNR = {snr_val:4.1f} dB | NMSE = {nmse_results[-1]:.4e} | BER {ber_summary}")

    fig, (ax_ber, ax_nmse) = plt.subplots(1, 2, figsize=(12, 5))

    for mod, color in zip(config.modulations, ["blue", "green", "red"]):
        ax_ber.semilogy(snr_eval_list, np.maximum(ber_results[mod], 1e-4), marker="o", lw=2, label=mod, color=color)
    ax_ber.set_xlabel("Nominal SNR (dB)")
    ax_ber.set_ylabel("Bit Error Rate (BER)")
    ax_ber.set_title("Equalized Oracle BER vs SNR (Rayleigh 8-tap)")
    ax_ber.grid(True, which="both", alpha=0.3)
    ax_ber.legend()

    ax_nmse.semilogy(snr_eval_list, nmse_results, marker="s", lw=2, color="purple", label="LS Preamble NMSE")
    ax_nmse.set_xlabel("Nominal SNR (dB)")
    ax_nmse.set_ylabel("NMSE")
    ax_nmse.set_title("Channel Estimation NMSE vs SNR (LS on Preamble)")
    ax_nmse.grid(True, which="both", alpha=0.3)
    ax_nmse.legend()

    fig.tight_layout()
    fig3_path = out_path / "demo_performance_curves.png"
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)
    print(f"[3/3] Saved Performance curves plot -> {fig3_path}\n")

    print("Demo completed successfully!")


def run_validation(config: OFDMConfig) -> None:
    """Run automated physical layer and architecture integrity checks."""
    print("=== Running OFDM Physical Layer Integrity Validation ===")
    seed_seq = np.random.SeedSequence(config.seed)
    bit_rng = np.random.default_rng(seed_seq.spawn(1)[0])

    # 1. Check Constellation Unit Energy
    print("\n[Check 1/6] Constellation Average Energy E[|s|^2]:")
    for mod in ["BPSK", "QPSK", "16QAM", "64QAM"]:
        c = get_constellation(mod)
        p = np.mean(np.abs(c) ** 2)
        print(f"  {mod:6s}: M={len(c):2d}, E[|s|^2] = {p:.14f}")
        assert abs(p - 1.0) < 1e-12, f"Energy of {mod} != 1.0"

    # 2. Check Loopback BER=0 with strictly no channel and no noise
    print("\n[Check 2/6] Strict Noiseless Loopback (CP=0 and CP=16) BER=0:")
    from ofdm.transmitter import generate_tx_frame, generate_preamble
    from ofdm.receiver import disassemble_frame, ofdm_demodulate, process_rx_frame
    from ofdm.modulation import demodulate_symbols
    for cp_val in [0, 16]:
        for mod in config.modulations:
            tx_sig, tx_b, tx_pay_freq, _ = generate_tx_frame(
                mod_type=mod,
                nfft=config.nfft,
                cp_length=cp_val,
                num_payload_symbols=config.num_payload_symbols,
                rng=bit_rng,
                preamble_seed=config.preamble_seed,
                norm=config.fft_norm,
            )
            _, pay_time = disassemble_frame(
                rx_signal=tx_sig,
                nfft=config.nfft,
                cp_length=cp_val,
                num_payload_symbols=config.num_payload_symbols,
            )
            rx_pay_freq = ofdm_demodulate(pay_time, norm=config.fft_norm)
            rx_b = demodulate_symbols(rx_pay_freq.reshape(-1), mod)
            ber_loop = calculate_ber(tx_b, rx_b)
            evm_loop = calculate_evm(tx_pay_freq.reshape(-1), rx_pay_freq.reshape(-1))
            assert ber_loop == 0.0, f"Loopback BER != 0 for {mod} at CP={cp_val}"
            assert evm_loop < 1e-12, f"Loopback EVM too large for {mod} at CP={cp_val}"
            print(f"  CP={cp_val:2d}, {mod:6s}: BER = {ber_loop:.4f}, EVM = {evm_loop:.2e}")

    # 3. Check Deterministic Noiseless FIR Y = H * X in Frequency Domain
    print("\n[Check 3/6] Deterministic Noiseless FIR Y = H * X verification:")
    from ofdm.receiver import compute_true_channel_response, compute_channel_nmse
    from ofdm.channel import generate_rayleigh_taps
    val_mod = "16QAM" if "16QAM" in config.modulations else config.modulations[0]
    cp_fir = max(config.cp_length, config.num_taps - 1)
    h_test = generate_rayleigh_taps(num_taps=config.num_taps, pdp=config.pdp, rng=bit_rng)
    H_true = compute_true_channel_response(h_test, nfft=config.nfft)

    tx_sig_fir, tx_bits_fir, tx_pay_fir, _ = generate_tx_frame(
        mod_type=val_mod,
        nfft=config.nfft,
        cp_length=cp_fir,
        num_payload_symbols=config.num_payload_symbols,
        rng=bit_rng,
        preamble_seed=config.preamble_seed,
        norm=config.fft_norm,
    )
    rx_sig_noiseless = np.convolve(tx_sig_fir, h_test)
    known_pre = generate_preamble(config.nfft, seed=config.preamble_seed)
    raw_A_fir, raw_B_fir, raw_C_fir, h_hat_fir = process_rx_frame(
        rx_signal=rx_sig_noiseless,
        known_preamble_freq=known_pre,
        nfft=config.nfft,
        cp_length=cp_fir,
        num_payload_symbols=config.num_payload_symbols,
        zf_epsilon=0.0,
        norm=config.fft_norm,
    )
    rx_pay_2d = raw_B_fir.reshape(config.num_payload_symbols, config.nfft)
    max_yh_err = float(np.max(np.abs(rx_pay_2d - (H_true[None, :] * tx_pay_fir))))
    nmse_noiseless = compute_channel_nmse(h_hat_fir, H_true)
    ber_noiseless = calculate_ber(tx_bits_fir, demodulate_symbols(raw_C_fir, val_mod))
    assert max_yh_err < 1e-12, f"Y != H * X error too high: {max_yh_err}"
    assert nmse_noiseless < 1e-14, f"Noiseless LS NMSE too high: {nmse_noiseless}"
    assert ber_noiseless == 0.0, f"Noiseless ZF BER != 0: {ber_noiseless}"
    print(f"  Noiseless Rayleigh {config.num_taps}-tap: max|Y - H*X| = {max_yh_err:.2e}, LS NMSE = {nmse_noiseless:.2e}, BER_C = {ber_noiseless:.4f}")

    # Sample frame for Check 5 RMS check
    res_fir = simulate_single_frame(
        mod_type=val_mod, channel_type=config.channel_types[0], snr_db=15.0, frame_id=2,
        config=config, bit_rng=bit_rng, chan_rng=bit_rng, noise_rng=bit_rng
    )

    # 4. Check AWGN complex64/complex128 noise on both I and Q
    print("\n[Check 4/6] AWGN Noise Variance on I and Q:")
    from ofdm.channel import add_awgn_noise
    for dtype in [np.complex64, np.complex128]:
        sig_test = np.ones(100000, dtype=dtype)
        _, noise_test, snr_m = add_awgn_noise(sig_test, snr_db=10.0, rng=bit_rng)
        var_I = np.var(noise_test.real)
        var_Q = np.var(noise_test.imag)
        expected_var_dim = (1.0 / 10.0) / 2.0  # 0.05
        print(f"  {dtype.__name__:10s}: var(I) = {var_I:.5f}, var(Q) = {var_Q:.5f} (target = {expected_var_dim:.5f})")
        assert abs(var_I - expected_var_dim) < 0.005, f"var(I) out of bounds for {dtype}"
        assert abs(var_Q - expected_var_dim) < 0.005, f"var(Q) out of bounds for {dtype}"

    # 5. Check RMS Normalization
    print("\n[Check 5/6] RMS Normalization check on A, B, C:")
    for br in ["A", "B", "C"]:
        t = res_fir[br]
        # power of tensor: sum of squares over row 0 and row 1 averaged over L
        rms_val = np.mean(t[0, :] ** 2 + t[1, :] ** 2)
        print(f"  Branch {br}: Shape = {t.shape}, dtype = {t.dtype}, mean(|z|^2) = {rms_val:.8f}")
        assert abs(rms_val - 1.0) < 1e-5, f"Branch {br} RMS not 1.0"
        assert t.dtype == np.float32, f"Branch {br} dtype is not float32"

    # 6. Check Dataset Split Disjointness
    print("\n[Check 6/6] Train/Val/Test Split Isolation:")
    data_dict, meta = generate_dataset(config, num_frames_per_condition=10, snr_list=[10.0])
    train_ids = set(data_dict["frame_ids"][data_dict["splits"] == 0])
    val_ids = set(data_dict["frame_ids"][data_dict["splits"] == 1])
    test_ids = set(data_dict["frame_ids"][data_dict["splits"] == 2])

    assert len(train_ids & val_ids) == 0, "Train and Val frame IDs overlap!"
    assert len(train_ids & test_ids) == 0, "Train and Test frame IDs overlap!"
    assert len(val_ids & test_ids) == 0, "Val and Test frame IDs overlap!"
    print(f"  Split counts: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print("  Splits are strictly disjoint at the frame level!")

    print("\n>>> ALL VALIDATION CHECKS PASSED SUCCESSFULLY! <<<\n")


def run_generate(
    config: OFDMConfig,
    num_frames: int,
    output_dir: str,
    snr_mode: str = "demo",
) -> None:
    """Generate and save a baseline dataset."""
    print(f"=== Generating OFDM Dataset ===")
    print(f"Num frames per condition: {num_frames}")
    print(f"SNR mode: {snr_mode}")
    print(f"Target directory: {Path(output_dir).resolve()}")

    snr_list = config.snr_db_range if snr_mode == "full" else config.demo_snr_db
    dataset_name = "ofdm_baseline_full" if snr_mode == "full" else "ofdm_baseline_demo"

    for suffix in (".npz", "_meta.json"):
        existing = Path(output_dir) / f"{dataset_name}{suffix}"
        if existing.exists():
            raise FileExistsError(f"Refusing to overwrite existing dataset: {existing}. Choose a new --output-dir.")

    data, meta = generate_dataset(
        config=config,
        num_frames_per_condition=num_frames,
        snr_list=snr_list,
        output_dir=output_dir,
        dataset_name=dataset_name,
    )

    print(f"\nGenerated total {meta['total_samples']} samples.")
    print(f"Tensor shapes:")
    print(f"  A: {data['A'].shape}, dtype: {data['A'].dtype}")
    print(f"  B: {data['B'].shape}, dtype: {data['B'].dtype}")
    print(f"  C: {data['C'].shape}, dtype: {data['C'].dtype}")
    print(f"  labels: {data['labels'].shape}, dtype: {data['labels'].dtype}")
    print(f"  snrs: {data['snrs'].shape}")
    print(f"  splits: train={np.sum(data['splits']==0)}, val={np.sum(data['splits']==1)}, test={np.sum(data['splits']==2)}")
    print("Dataset generation completed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="OFDM Physical Layer Simulation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    demo_p = subparsers.add_parser("demo", help="Run small demo and generate figures")
    demo_p.add_argument("--config", type=str, default=None, help="Path to config file")
    demo_p.add_argument("--output-dir", type=str, default=str(OFDM_OUTPUTS_DIR / "demo"), help="Directory for output plots (default: outputs/ofdm/demo)")

    val_p = subparsers.add_parser("validate", help="Run automated integrity checks")
    val_p.add_argument("--config", type=str, default=None, help="Path to config file")

    gen_p = subparsers.add_parser("generate", help="Generate verification or full dataset")
    gen_p.add_argument("--config", type=str, default=None, help="Path to config file")
    gen_p.add_argument("--num-frames", type=int, default=10, help="Frames per condition")
    gen_p.add_argument("--snr-mode", choices=["demo", "full"], default="demo", help="Use demo_snr_db or snr_db_range")
    gen_p.add_argument("--output-dir", type=str, default=None, help="New dataset directory (default: data/demo or data/research, unique per run)")

    args = parser.parse_args()

    explicit_config = getattr(args, "config", None)
    if explicit_config is not None:
        config_path = resolve_project_path(explicit_config)
        if not config_path.exists():
            raise FileNotFoundError(f"Specified configuration file does not exist: {config_path}")
        config = OFDMConfig.from_json(config_path)
    else:
        default_path = REPO_ROOT / "ofdm" / "configs" / "ofdm_baseline.json"
        if default_path.exists():
            config = OFDMConfig.from_json(default_path)
        else:
            config = OFDMConfig()

    if args.command == "demo" or args.command is None:
        run_demo(config, output_dir=getattr(args, "output_dir", str(OFDM_OUTPUTS_DIR / "demo")))
    elif args.command == "validate":
        run_validation(config)
    elif args.command == "generate":
        run_generate(
            config,
            num_frames=args.num_frames,
            output_dir=args.output_dir or str(
                DATA_DIR / ("research" if args.snr_mode == "full" else "demo")
                / f"cli_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"
            ),
            snr_mode=getattr(args, "snr_mode", "demo"),
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
