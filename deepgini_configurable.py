# -*- coding: utf-8 -*-
"""Select DBFuzz seeds with the original DeepGini priority score.

DeepGini ranks a test x by 1 - sum_k p_k(x)^2.  This script takes the
highest-ranked K tests as seeds.  Boundary information and ground-truth labels
are used only after selection to evaluate the resulting seed set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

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
from Exp2.exp2_configurable import load_test_data, set_global_seed  # noqa: E402


def prediction_probabilities(raw: np.ndarray) -> tuple[np.ndarray, str]:
    """Use softmax only when the saved classifier outputs logits."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 2 or not np.isfinite(raw).all():
        raise ValueError("Model output must be a finite (samples, classes) matrix")
    row_sums = raw.sum(axis=1)
    if (np.all(raw >= -1e-6) and np.all(raw <= 1 + 1e-6)
            and np.allclose(row_sums, 1.0, atol=1e-4)):
        return raw, "probabilities"
    return tf.nn.softmax(raw, axis=1).numpy(), "logits_softmax"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepGini seed selection")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--rnn_type", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--boundary_path", required=True,
                        help="Used only for post-selection boundary metrics")
    parser.add_argument("--prepared_data_dir", default="prepared_data")
    parser.add_argument("--rnn_layer_name", default=None)
    parser.add_argument("--num_seeds", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--out_dir", default="Exp2/Seeds/DeepGini")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)
    if args.num_seeds < 1 or args.batch_size < 1:
        raise ValueError("num_seeds and batch_size must be positive")
    set_global_seed(args.random_seed)

    x_test, y_test = load_test_data(args)
    if args.num_seeds > len(x_test):
        raise ValueError(f"num_seeds={args.num_seeds} exceeds pool size {len(x_test)}")
    model = load_latest_model(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        model_path=args.model_path,
        compile_model=False,
    )

    selection_start = time.perf_counter()
    raw = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    probabilities, output_kind = prediction_probabilities(raw)
    scores = 1.0 - np.sum(probabilities ** 2, axis=1)
    # Stable sorting breaks equal-score ties by their original test-set index.
    ranked_indices = np.argsort(-scores, kind="stable").astype(np.int64)
    indices = ranked_indices[:args.num_seeds]
    selection_seconds = time.perf_counter() - selection_start

    # Everything below is evaluation; it cannot affect the selected indices.
    evaluation_start = time.perf_counter()
    boundary_data = load_latest_boundary(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        boundary_path=args.boundary_path,
    )
    h_selected = extract_hidden_states(
        model=model,
        x_batch=x_test[indices],
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
        verbose=0,
    )
    h_boundary = get_boundary_hidden_states(
        model=model,
        boundary_data=boundary_data,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
    )
    distances = hidden_distance_matrix(h_selected, h_boundary)
    min_dist = distances.min(axis=1).astype(np.float32)
    region_id = distances.argmin(axis=1).astype(np.int64)
    pred_labels = probabilities[indices].argmax(axis=1)
    correct = pred_labels == y_test[indices]
    error_pairs = set(zip(y_test[indices][~correct].tolist(),
                          pred_labels[~correct].tolist()))
    avg_min_dist = float(min_dist.mean())
    selected_metrics = {
        "avg_min_dist": avg_min_dist,
        "prox": float(1.0 / (avg_min_dist + 1e-8)),
        "Hdiv": float(compute_entropy_from_regions(
            selected_regions=region_id,
            num_regions=len(h_boundary),
            normalize=True,
        )),
        "seed_accuracy": float(correct.mean()),
        "preexisting_errors": int((~correct).sum()),
        "distinct_error_pairs": len(error_pairs),
        "mean_deepgini_score": float(scores[indices].mean()),
    }
    evaluation_seconds = time.perf_counter() - evaluation_start

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = out_dir / make_seed_filename(
        args.dataset, args.rnn_type, "deepgini", timestamp)
    metrics_path = out_dir / f"metrics_seeds_{args.dataset}_{args.rnn_type}_deepgini_{timestamp}.json"
    meta = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "rnn_type": args.rnn_type,
        "mode": "deepgini",
        "score_formula": "1 - sum_k p_k(x)^2",
        "output_kind": output_kind,
        "model_path": args.model_path,
        "boundary_path": args.boundary_path,
        "prepared_data_dir": args.prepared_data_dir,
        "num_test": int(len(x_test)),
        "num_seeds": int(len(indices)),
        "num_boundaries": int(len(h_boundary)),
        "random_seed": args.random_seed,
        "selection_seconds": selection_seconds,
        "evaluation_seconds": evaluation_seconds,
        "selected_metrics": selected_metrics,
    }
    np.savez_compressed(
        seed_path,
        seeds=x_test[indices].astype(np.float32),
        labels=y_test[indices].astype(np.int64),
        indices=indices,
        min_dist=min_dist,
        region_id=region_id,
        deepgini_scores=scores[indices].astype(np.float64),
        ranked_indices=ranked_indices,
        meta_json=np.array(json.dumps(meta, ensure_ascii=False, indent=2)),
    )
    metrics_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Seed file: {seed_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Selected: {len(indices)}/{len(x_test)}; model output: {output_kind}")
    print(f"Seed accuracy: {selected_metrics['seed_accuracy']:.6f}; "
          f"preexisting errors: {selected_metrics['preexisting_errors']}")
    print(f"Selection seconds: {selection_seconds:.2f}; "
          f"evaluation seconds: {evaluation_seconds:.2f}")


if __name__ == "__main__":
    main()
