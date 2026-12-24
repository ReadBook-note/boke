# -*- coding: utf-8 -*-
"""Static KMNC seed selection adapted from DeepHunter's coverage feedback.

DeepHunter itself is an iterative coverage-guided fuzzer: it mutates seeds,
keeps coverage-increasing mutants, and schedules queue entries by fuzz count.
This script isolates only coverage-guided *selection* from a fixed test pool so
that it can be compared with the other Exp2 seed selectors. It is therefore a
DeepHunter-inspired adaptation, not a full reproduction of the fuzzer.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boundary_utils_configurable import (  # noqa: E402
    canonical_dataset_name,
    canonical_rnn_type,
    compute_entropy_from_regions,
    extract_hidden_states,
    get_boundary_hidden_states,
    hidden_distance_matrix,
    load_latest_boundary,
    load_latest_model,
    load_prepared_data,
    make_seed_filename,
)
from Exp2.exp2_configurable import load_test_data, set_global_seed  # noqa: E402


def kmnc_cells(test_states, train_states, sections):
    """One KMNC section per (sample, final-state neuron); -1 is out of range."""
    if test_states.ndim != 2 or train_states.ndim != 2:
        raise ValueError("Expected 2-D hidden-state arrays")
    if test_states.shape[1] != train_states.shape[1]:
        raise ValueError("Train/test hidden-state dimensions differ")
    low = train_states.min(axis=0).astype(np.float64)
    high = train_states.max(axis=0).astype(np.float64)
    width = high - low
    valid_neurons = width > 1e-12
    safe_width = np.where(valid_neurons, width, 1.0)
    positions = (test_states.astype(np.float64) - low) / safe_width
    in_range = valid_neurons[None, :] & (positions >= 0.0) & (positions <= 1.0)
    bins = np.minimum((np.clip(positions, 0.0, 1.0) * sections).astype(np.int32), sections - 1)
    neuron_ids = np.arange(test_states.shape[1], dtype=np.int32)[None, :]
    cells = np.where(in_range, neuron_ids * sections + bins, -1).astype(np.int32)
    return cells, int(valid_neurons.sum())


def select_by_marginal_coverage(cells, count, sections, seed, progress_every=100):
    """Greedy maximum marginal KMNC gain, with seeded random tie-breaking."""
    n_samples, n_neurons = cells.shape
    if count < 1 or count > n_samples:
        raise ValueError("num_seeds must be within the candidate-pool size")
    num_cells = n_neurons * sections
    valid = cells.ravel() >= 0
    flat_cells = cells.ravel()[valid]
    flat_rows = np.repeat(np.arange(n_samples, dtype=np.int32), n_neurons)[valid]
    order = np.argsort(flat_cells, kind="stable")
    sorted_rows = flat_rows[order]
    offsets = np.empty(num_cells + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(flat_cells, minlength=num_cells), out=offsets[1:])

    gain = (cells >= 0).sum(axis=1).astype(np.int32)
    covered = np.zeros(num_cells, dtype=bool)
    chosen = np.empty(count, dtype=np.int64)
    gains_at_pick = np.empty(count, dtype=np.int32)
    rng = np.random.default_rng(seed)

    for step in range(count):
        best_gain = int(gain.max())
        candidates = np.flatnonzero(gain == best_gain)
        idx = int(rng.choice(candidates))
        chosen[step] = idx
        gains_at_pick[step] = best_gain
        if best_gain > 0:
            sample_cells = cells[idx]
            fresh = sample_cells[(sample_cells >= 0) & ~covered[np.maximum(sample_cells, 0)]]
            for cell in fresh:
                covered[cell] = True
                gain[sorted_rows[offsets[cell]:offsets[cell + 1]]] -= 1
        gain[idx] = -1
        if progress_every and (step + 1) % progress_every == 0:
            print(f"[DeepHunter-KMNC] selected {step + 1}/{count}", flush=True)
    return chosen, gains_at_pick, int(covered.sum()), int(len(np.unique(flat_cells)))


def parse_args():
    parser = argparse.ArgumentParser(description="DeepHunter-inspired static KMNC seed selection")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--rnn_type", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--boundary_path", required=True, help="Post-selection evaluation only")
    parser.add_argument("--prepared_data_dir", default="prepared_data")
    parser.add_argument("--rnn_layer_name", default=None)
    parser.add_argument("--num_seeds", type=int, default=1000)
    parser.add_argument("--kmnc_sections", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--out_dir", default="Exp2/Seeds/DeepHunter")
    return parser.parse_args()


def main():
    args = parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)
    if args.num_seeds < 1 or args.kmnc_sections < 2 or args.batch_size < 1:
        raise ValueError("num_seeds/batch_size must be positive; kmnc_sections must be >= 2")
    set_global_seed(args.random_seed)
    x_test, y_test = load_test_data(args)
    x_train, _ = load_prepared_data(args.dataset, args.prepared_data_dir, split="train")
    if args.num_seeds > len(x_test):
        raise ValueError("num_seeds exceeds the test-pool size")
    model = load_latest_model(args.dataset, args.rnn_type,
                              model_path=args.model_path, compile_model=False)

    selection_start = time.perf_counter()
    h_train = extract_hidden_states(model, x_train, args.rnn_type,
                                    args.rnn_layer_name, batch_size=args.batch_size)
    h_test = extract_hidden_states(model, x_test, args.rnn_type,
                                   args.rnn_layer_name, batch_size=args.batch_size)
    cells, valid_neurons = kmnc_cells(h_test, h_train, args.kmnc_sections)
    indices, marginal_gains, covered_cells, pool_cells = select_by_marginal_coverage(
        cells, args.num_seeds, args.kmnc_sections, args.random_seed)
    selection_seconds = time.perf_counter() - selection_start

    # Labels, class predictions and decision boundaries cannot affect selection.
    evaluation_start = time.perf_counter()
    raw_predictions = model.predict(x_test[indices], batch_size=args.batch_size, verbose=0)
    predicted_labels = np.asarray(raw_predictions).argmax(axis=1)
    correct = predicted_labels == y_test[indices]
    boundary_data = load_latest_boundary(args.dataset, args.rnn_type,
                                         boundary_path=args.boundary_path)
    h_boundary = get_boundary_hidden_states(model, boundary_data, args.rnn_type,
                                            args.rnn_layer_name, batch_size=args.batch_size)
    distances = hidden_distance_matrix(h_test[indices], h_boundary)
    min_dist = distances.min(axis=1).astype(np.float32)
    region_id = distances.argmin(axis=1).astype(np.int64)
    avg_min_dist = float(min_dist.mean())
    selected_metrics = {
        "preexisting_errors": int((~correct).sum()),
        "seed_accuracy": float(correct.mean()),
        "avg_min_dist": avg_min_dist,
        "prox": float(1.0 / (avg_min_dist + 1e-8)),
        "Hdiv": float(compute_entropy_from_regions(region_id, len(h_boundary), normalize=True)),
        "selected_kmnc_coverage": float(covered_cells / (valid_neurons * args.kmnc_sections)),
        "pool_kmnc_coverage": float(pool_cells / (valid_neurons * args.kmnc_sections)),
        "covered_kmnc_cells": covered_cells,
        "mean_marginal_gain": float(marginal_gains.mean()),
    }
    evaluation_seconds = time.perf_counter() - evaluation_start

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    method = "deephunter_kmnc"
    seed_path = out_dir / make_seed_filename(args.dataset, args.rnn_type, method, timestamp)
    metrics_path = out_dir / f"metrics_seeds_{args.dataset}_{args.rnn_type}_{method}_{timestamp}.json"
    meta = {
        "timestamp": timestamp, "dataset": args.dataset, "rnn_type": args.rnn_type,
        "mode": method,
        "method_note": "Static maximum-marginal-KMNC adaptation of DeepHunter coverage feedback; not the full iterative DeepHunter fuzzer",
        "coverage_layer": args.rnn_layer_name or f"{args.rnn_type}_feature",
        "kmnc_sections": args.kmnc_sections,
        "train_range_source": "prepared_data training split",
        "model_path": args.model_path, "boundary_path": args.boundary_path,
        "prepared_data_dir": args.prepared_data_dir,
        "num_test": int(len(x_test)), "num_seeds": int(len(indices)),
        "num_boundaries": int(len(h_boundary)), "random_seed": args.random_seed,
        "selection_seconds": selection_seconds, "evaluation_seconds": evaluation_seconds,
        "selected_metrics": selected_metrics,
    }
    np.savez_compressed(seed_path, seeds=x_test[indices].astype(np.float32),
                        labels=y_test[indices].astype(np.int64), indices=indices,
                        min_dist=min_dist, region_id=region_id,
                        marginal_kmnc_gain=marginal_gains,
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False, indent=2)))
    metrics_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path = out_dir / "summary.csv"
    columns = ["dataset", "model", "candidate_count", "selected_count", "preexisting_errors",
               "Hdiv", "selection_seconds", "evaluation_seconds", "kmnc_sections",
               "selected_kmnc_coverage", "seed_file", "metrics_file"]
    row = [args.dataset, args.rnn_type.upper(), len(x_test), len(indices),
           selected_metrics["preexisting_errors"], f"{selected_metrics['Hdiv']:.6f}",
           f"{selection_seconds:.6f}", f"{evaluation_seconds:.6f}", args.kmnc_sections,
           f"{selected_metrics['selected_kmnc_coverage']:.6f}", str(seed_path), str(metrics_path)]
    with summary_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(columns)
        writer.writerow(row)
    print(f"Seed file: {seed_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Selected: {len(indices)}/{len(x_test)}; preexisting errors: {selected_metrics['preexisting_errors']}")
    print(f"Hdiv: {selected_metrics['Hdiv']:.6f}; KMNC: {selected_metrics['selected_kmnc_coverage']:.6f}")
    print(f"Selection seconds: {selection_seconds:.2f}; evaluation seconds: {evaluation_seconds:.2f}")


if __name__ == "__main__":
    main()
