# -*- coding: utf-8 -*-
"""ATS seed selection (Gao et al., ICSE 2022) for the DBFuzz test pool.

Selection uses model outputs only. Labels and boundaries are evaluated after
the selection so that all seed selectors can be compared on the same pool.
"""

from __future__ import annotations

import argparse
import csv
import itertools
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
    make_seed_filename,
)
from Exp2.deepgini_configurable import prediction_probabilities  # noqa: E402
from Exp2.exp2_configurable import load_test_data, set_global_seed  # noqa: E402


class IntervalUnion:
    """Exact union of closed intervals on [0, 1]; lengths ignore endpoints."""

    def __init__(self):
        self.starts = np.empty(0, dtype=np.float64)
        self.ends = np.empty(0, dtype=np.float64)
        self.prefix = np.empty(0, dtype=np.float64)
        self.length = 0.0

    def _covered_until(self, x):
        if not len(self.starts):
            return np.zeros_like(x, dtype=np.float64)
        pos = np.searchsorted(self.starts, x, side="right") - 1
        good = pos >= 0
        safe_pos = np.maximum(pos, 0)
        previous = np.where(safe_pos > 0, self.prefix[np.maximum(safe_pos - 1, 0)], 0.0)
        inside = np.clip(x - self.starts[safe_pos], 0.0, self.ends[safe_pos] - self.starts[safe_pos])
        return np.where(good, previous + inside, 0.0)

    def score(self, lo, hi):
        width = hi - lo
        overlap = self._covered_until(hi) - self._covered_until(lo)
        novelty = np.maximum(width - overlap, 0.0)
        union_length = self.length + novelty
        return np.divide(novelty, union_length,
                         out=np.zeros_like(novelty), where=union_length > 0)

    def add(self, lo, hi):
        if hi <= lo:
            return
        starts = np.append(self.starts, lo)
        ends = np.append(self.ends, hi)
        order = np.argsort(starts, kind="stable")
        starts, ends = starts[order], ends[order]
        merged_starts, merged_ends = [float(starts[0])], [float(ends[0])]
        for start, end in zip(starts[1:], ends[1:]):
            if start <= merged_ends[-1]:
                merged_ends[-1] = max(merged_ends[-1], float(end))
            else:
                merged_starts.append(float(start))
                merged_ends.append(float(end))
        self.starts = np.asarray(merged_starts)
        self.ends = np.asarray(merged_ends)
        self.prefix = np.cumsum(self.ends - self.starts)
        self.length = float(self.prefix[-1])


def construct_patterns(probabilities, eta):
    """Project onto each (i,p,q) simplex, then extend to its opposite edge."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    n_samples, n_classes = probabilities.shape
    if n_classes < 3:
        raise ValueError("ATS requires at least three output classes")
    predicted = np.argmax(probabilities, axis=1)
    pairs = {
        i: list(itertools.combinations((c for c in range(n_classes) if c != i), 2))
        for i in range(n_classes)
    }
    n_domains = (n_classes - 1) * (n_classes - 2) // 2
    lower = np.empty((n_samples, n_domains), dtype=np.float64)
    upper = np.empty_like(lower)
    for i in range(n_classes):
        ids = np.flatnonzero(predicted == i)
        if not len(ids):
            continue
        y = probabilities[ids]
        p = np.asarray([pair[0] for pair in pairs[i]])
        q = np.asarray([pair[1] for pair in pairs[i]])
        outside = 1.0 - y[:, i, None] - y[:, p] - y[:, q]
        # Orthogonal projection to the affine (i,p,q) simplex adds the
        # discarded probability mass equally to the three coordinates.
        projected_p = y[:, p] + outside / 3.0
        projected_q = y[:, q] + outside / 3.0
        center = np.divide(projected_p, projected_p + projected_q,
                           out=np.full_like(projected_p, 0.5),
                           where=(projected_p + projected_q) > 0)
        width = (1.0 - y[:, i, None]) / eta
        lower[ids] = np.clip(center - width / 2.0, 0.0, 1.0)
        upper[ids] = np.clip(center + width / 2.0, 0.0, 1.0)
    return predicted, lower, upper


def select_ats(probabilities, num_seeds, eta, progress_every=100):
    predicted, lower, upper = construct_patterns(probabilities, eta)
    n_samples, n_domains = lower.shape
    n_classes = probabilities.shape[1]
    selected = np.zeros(n_samples, dtype=bool)
    chosen = []
    unions = [[IntervalUnion() for _ in range(n_domains)] for _ in range(n_classes)]
    quota = num_seeds // n_classes

    def scores_for(ids, class_id):
        scores = np.zeros(len(ids), dtype=np.float64)
        for d, union in enumerate(unions[class_id]):
            scores += union.score(lower[ids, d], upper[ids, d])
        return scores

    def choose(idx):
        class_id = int(predicted[idx])
        selected[idx] = True
        chosen.append(int(idx))
        for d, union in enumerate(unions[class_id]):
            union.add(float(lower[idx, d]), float(upper[idx, d]))
        if progress_every and len(chosen) % progress_every == 0:
            print(f"[ATS] selected {len(chosen)}/{num_seeds}", flush=True)

    # Algorithm 1, first phase: at most floor(N/n) per predicted class.
    exhausted_classes = set()
    for _ in range(quota):
        for class_id in range(n_classes):
            if class_id in exhausted_classes:
                continue
            ids = np.flatnonzero((predicted == class_id) & ~selected)
            if not len(ids):
                exhausted_classes.add(class_id)
                continue
            fitness = scores_for(ids, class_id)
            best = int(np.argmax(fitness))
            if fitness[best] <= 1e-12:
                exhausted_classes.add(class_id)
                continue
            choose(int(ids[best]))

    # Algorithm 1, second phase: global best marginal pattern fitness.
    # Once all novelty vanishes it cannot reappear as unions only grow.
    fallback_count = 0
    fallback_indices = None
    while len(chosen) < num_seeds:
        if fallback_indices is not None:
            idx = int(fallback_indices[fallback_count])
            fallback_count += 1
            choose(idx)
            continue
        best_idx, best_score = -1, -1.0
        for class_id in range(n_classes):
            ids = np.flatnonzero((predicted == class_id) & ~selected)
            if not len(ids):
                continue
            fitness = scores_for(ids, class_id)
            best = int(np.argmax(fitness))
            candidate = int(ids[best])
            if fitness[best] > best_score + 1e-12 or (
                abs(fitness[best] - best_score) <= 1e-12 and candidate < best_idx
            ):
                best_idx, best_score = candidate, float(fitness[best])
        if best_score <= 1e-12:
            remaining = np.flatnonzero(~selected)
            widths = np.sum(upper[remaining] - lower[remaining], axis=1)
            fallback_indices = remaining[np.argsort(-widths, kind="stable")]
            fallback_count = 0
            continue
        choose(best_idx)
    return np.asarray(chosen, dtype=np.int64), int(len(fallback_indices)) if fallback_indices is not None else 0


def parse_args():
    parser = argparse.ArgumentParser(description="ATS seed selection")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--rnn_type", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--boundary_path", required=True,
                        help="For post-selection metrics only")
    parser.add_argument("--prepared_data_dir", default="prepared_data")
    parser.add_argument("--rnn_layer_name", default=None)
    parser.add_argument("--num_seeds", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--eta", type=float, default=5.0,
                        help="Interval granularity; 5 is the paper's worked example")
    parser.add_argument("--out_dir", default="Exp2/Seeds/ATS")
    return parser.parse_args()


def main():
    args = parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)
    if args.num_seeds < 1 or args.batch_size < 1 or args.eta <= 0:
        raise ValueError("num_seeds, batch_size and eta must be positive")
    set_global_seed(args.random_seed)
    x_test, y_test = load_test_data(args)
    if args.num_seeds > len(x_test):
        raise ValueError("num_seeds exceeds candidate count")
    model = load_latest_model(args.dataset, args.rnn_type,
                              model_path=args.model_path, compile_model=False)

    start = time.perf_counter()
    raw = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    probabilities, output_kind = prediction_probabilities(raw)
    indices, fallback_candidates = select_ats(probabilities, args.num_seeds, args.eta)
    selection_seconds = time.perf_counter() - start

    evaluation_start = time.perf_counter()
    boundary_data = load_latest_boundary(args.dataset, args.rnn_type,
                                         boundary_path=args.boundary_path)
    h_selected = extract_hidden_states(model, x_test[indices], args.rnn_type,
                                       args.rnn_layer_name, batch_size=args.batch_size,
                                       verbose=0)
    h_boundary = get_boundary_hidden_states(model, boundary_data, args.rnn_type,
                                            args.rnn_layer_name, batch_size=args.batch_size)
    distances = hidden_distance_matrix(h_selected, h_boundary)
    min_dist = distances.min(axis=1).astype(np.float32)
    region_id = distances.argmin(axis=1).astype(np.int64)
    predicted_labels = probabilities[indices].argmax(axis=1)
    correct = predicted_labels == y_test[indices]
    error_pairs = set(zip(y_test[indices][~correct].tolist(),
                          predicted_labels[~correct].tolist()))
    avg_min_dist = float(min_dist.mean())
    selected_metrics = {
        "avg_min_dist": avg_min_dist,
        "prox": float(1.0 / (avg_min_dist + 1e-8)),
        "Hdiv": float(compute_entropy_from_regions(region_id, len(h_boundary), normalize=True)),
        "seed_accuracy": float(correct.mean()),
        "preexisting_errors": int((~correct).sum()),
        "distinct_error_pairs": len(error_pairs),
        "predicted_class_counts": np.bincount(predicted_labels, minlength=probabilities.shape[1]).tolist(),
    }
    evaluation_seconds = time.perf_counter() - evaluation_start

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = out_dir / make_seed_filename(args.dataset, args.rnn_type, "ats", timestamp)
    metrics_path = out_dir / f"metrics_seeds_{args.dataset}_{args.rnn_type}_ats_{timestamp}.json"
    meta = {
        "timestamp": timestamp, "dataset": args.dataset, "rnn_type": args.rnn_type,
        "mode": "ats", "eta": args.eta,
        "eta_note": "5 is taken from the source paper's worked example; no experimental default is stated there",
        "output_kind": output_kind, "model_path": args.model_path,
        "boundary_path": args.boundary_path, "prepared_data_dir": args.prepared_data_dir,
        "num_test": int(len(x_test)), "num_seeds": int(len(indices)),
        "num_boundaries": int(len(h_boundary)), "random_seed": args.random_seed,
        "selection_seconds": selection_seconds, "evaluation_seconds": evaluation_seconds,
        "fallback_candidates": fallback_candidates, "selected_metrics": selected_metrics,
    }
    np.savez_compressed(seed_path, seeds=x_test[indices].astype(np.float32),
                        labels=y_test[indices].astype(np.int64), indices=indices,
                        min_dist=min_dist, region_id=region_id,
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False, indent=2)))
    metrics_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path = out_dir / "summary.csv"
    columns = ["dataset", "model", "candidate_count", "selected_count", "seed_accuracy",
               "preexisting_errors", "distinct_error_pairs", "avg_min_dist", "Hdiv",
               "selection_seconds", "evaluation_seconds", "eta", "seed_file", "metrics_file"]
    row = [args.dataset, args.rnn_type.upper(), len(x_test), len(indices),
           selected_metrics["seed_accuracy"], selected_metrics["preexisting_errors"],
           selected_metrics["distinct_error_pairs"], f"{avg_min_dist:.6f}",
           f"{selected_metrics['Hdiv']:.6f}", f"{selection_seconds:.6f}",
           f"{evaluation_seconds:.6f}", args.eta, str(seed_path), str(metrics_path)]
    with summary_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(columns)
        writer.writerow(row)
    print(f"Seed file: {seed_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Selected: {len(indices)}/{len(x_test)}; output: {output_kind}")
    print(f"Seed accuracy: {selected_metrics['seed_accuracy']:.6f}; "
          f"preexisting errors: {selected_metrics['preexisting_errors']}")
    print(f"Selection seconds: {selection_seconds:.2f}; "
          f"evaluation seconds: {evaluation_seconds:.2f}")


if __name__ == "__main__":
    main()
