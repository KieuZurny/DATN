"""Measured CPU latency for selected scenario checkpoints and a known-modulation reference."""
from __future__ import annotations

import csv
import json
import platform
import time

import numpy as np
import torch

from Cnn.data import compute_file_sha256
from Cnn.evaluate import load_model_checkpoint
from Cnn.model import benchmark_branch_pipeline_latency
from Cnn.scenario_experiment import SCENARIOS
from ofdm.config import OFDMConfig
from ofdm.modulation import demodulate_symbols
from ofdm.project_paths import resolve_project_path
from ofdm.receiver import process_rx_frame
from ofdm.transmitter import generate_preamble, generate_tx_frame
from ofdm.channel import apply_channel


def _traditional_latency(config, warmup, runs):
    rng = np.random.default_rng(config.seed)
    modulation = config.modulations[0]
    signal, _, _, _ = generate_tx_frame(modulation, nfft=config.nfft, cp_length=config.cp_length,
        num_payload_symbols=config.num_payload_symbols, rng=rng, preamble_seed=config.preamble_seed, norm=config.fft_norm)
    channel = "rayleigh" if "rayleigh" in config.channel_types else config.channel_types[0]
    received, _, _ = apply_channel(signal, channel_type=channel, snr_db=10.0,
        num_taps=config.num_taps, pdp=config.pdp, chan_rng=rng, noise_rng=rng)
    preamble = generate_preamble(config.nfft, seed=config.preamble_seed)

    def once():
        _, _, equalized, _ = process_rx_frame(received, preamble, nfft=config.nfft,
            cp_length=config.cp_length, num_payload_symbols=config.num_payload_symbols,
            zf_epsilon=config.zf_epsilon, norm=config.fft_norm)
        demodulate_symbols(equalized, modulation)

    for _ in range(warmup):
        once()
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        once()
        timings.append((time.perf_counter() - started) * 1000)
    return {"mean_ms": float(np.mean(timings)), "std_ms": float(np.std(timings)),
            "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
            "steps_included": "CP removal + FFT + LS/ZF + demapping with known modulation",
            "assumed_modulation": modulation}


def benchmark_scenario_run(run_dir, selections, *, benchmark_id, warmup=10, runs=50, progress_callback=None):
    if type(runs) is not int or not 5 <= runs <= 1000 or type(warmup) is not int or not 0 <= warmup <= 100:
        raise ValueError("Benchmark requires 5..1000 repetitions and 0..100 warmup runs")
    directory = resolve_project_path(run_dir)
    manifest = json.loads((directory / "scenario_manifest.json").read_text(encoding="utf-8"))
    protocol = {"benchmark_id": benchmark_id, "device": "cpu", "batch_size": 1,
                "warmup": warmup, "num_runs": runs, "torch_threads": torch.get_num_threads(),
                "platform": platform.platform(), "processor": platform.processor(),
                "torch_version": str(torch.__version__), "snr_db": 10.0,
                "scope": "CNN-only and DSP+CNN classification; reference DSP+demapping assumes known modulation"}
    rows = []
    total = len(selections) * len(SCENARIOS)
    for scenario in SCENARIOS:
        source = manifest["scenario_datasets"][scenario]
        config = OFDMConfig.from_dict(source["config"], strict=False)
        reference = None
        for branch, seed in selections:
            if branch not in {"A", "B", "C"} or type(seed) is not int:
                raise ValueError("Invalid benchmark branch/seed")
            if progress_callback and progress_callback(len(rows), total) is False:
                raise RuntimeError("Benchmark cancelled")
            checkpoint = directory / f"branch_{branch}" / f"seed_{seed}" / "best.pt"
            if manifest.get('persistent'):
                from Cnn.ram_state import checkpoint_for
                checkpoint=checkpoint_for(directory,branch,seed)
            model, metadata = load_model_checkpoint(checkpoint, torch.device("cpu"))
            recorded = metadata.get("scenario_datasets", {}).get(scenario, {})
            if (recorded.get("benchmark_fingerprint") != source.get("benchmark_fingerprint")
                    or recorded.get("npz_sha256") != source.get("npz_sha256")
                    or recorded.get("json_sha256") != source.get("json_sha256")):
                raise ValueError("Checkpoint scenario provenance does not match the benchmark configuration")
            if reference is None:
                reference = _traditional_latency(config, warmup, runs)
            latency = benchmark_branch_pipeline_latency(model, branch, config, device="cpu", num_warmup=warmup, num_runs=runs)
            rows.append({"scenario": scenario, "branch": branch, "seed": seed,
                         "checkpoint_sha256": compute_file_sha256(checkpoint),
                         "latency": latency, "traditional": reference})
    if progress_callback and progress_callback(total, total) is False:
        raise RuntimeError("Benchmark cancelled")
    report = {"protocol": protocol, "results": rows}
    (directory / "scenario_latency.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (directory / "scenario_latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "branch", "seed", "device", "num_runs", "cnn_mean_ms",
            "pipeline_mean_ms", "pipeline_p95_ms", "reference_known_modulation_mean_ms"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"scenario": row["scenario"], "branch": row["branch"], "seed": row["seed"],
                "device": "cpu", "num_runs": runs, "cnn_mean_ms": row["latency"]["cnn_forward"]["mean_ms"],
                "pipeline_mean_ms": row["latency"]["branch_pipeline"]["mean_ms"],
                "pipeline_p95_ms": row["latency"]["branch_pipeline"]["p95_ms"],
                "reference_known_modulation_mean_ms": row["traditional"]["mean_ms"]})
    return report
