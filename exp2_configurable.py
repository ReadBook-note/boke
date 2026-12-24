# exp2_configurable.py
# -*- coding: utf-8 -*-
"""
统一版 Exp2：种子选择实验脚本。

功能：
    1. 读取 prepared_data/{dataset}/ 中的测试集；
    2. 读取指定模型 .h5；
    3. 读取指定 boundaries_*.npz；
    4. 在隐藏状态空间计算测试样本到决策边界的距离；
    5. 支持 random / ga 两种种子选择；
    6. 保存 selected_seeds_*.npz 和 metrics_*.json/.txt。

依赖：
    boundary_utils_configurable.py

推荐保存位置：
    C:\\4-Code\\A-DBFuzz\\exp2_configurable.py
或：
    C:\\4-Code\\A-DBFuzz\\Exp2\\exp2_configurable.py
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# -----------------------------
# NumPy >= 1.24 兼容旧别名
# -----------------------------
for alias, actual in {
    "bool": bool, "int": int, "float": float, "complex": complex, "object": object
}.items():
    if not hasattr(np, alias):
        setattr(np, alias, actual)

import tensorflow as tf

# 允许脚本放在项目根目录或 Exp2 子目录中运行
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent if THIS_DIR.name.lower() == "exp2" else THIS_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in {"1", "true", "yes", "y", "t"}


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def load_test_data(args):
    x_test, y_test = load_prepared_data(
        dataset=args.dataset,
        prepared_data_dir=args.prepared_data_dir,
        split="test",
    )
    y_test = np.asarray(y_test)
    if y_test.ndim > 1:
        y_test = np.argmax(y_test, axis=1)
    return x_test.astype(np.float32), y_test.astype(np.int64).reshape(-1)


def compute_basic_metrics(min_dist_selected, region_selected, num_regions, normalize_entropy=True):
    avg_min_dist = float(np.mean(min_dist_selected))
    prox = float(1.0 / (avg_min_dist + 1e-8))
    hdiv = float(
        compute_entropy_from_regions(
            selected_regions=region_selected,
            num_regions=num_regions,
            normalize=normalize_entropy,
        )
    )
    return avg_min_dist, prox, hdiv


def run_random_selection(n_samples, min_dist, region_id, num_regions, num_seeds, seed, normalize_entropy):
    rng = np.random.default_rng(seed)
    if num_seeds > n_samples:
        raise ValueError(f"num_seeds={num_seeds} 大于测试集样本数 {n_samples}")

    indices = rng.choice(n_samples, size=num_seeds, replace=False).astype(np.int64)
    avg_min_dist, prox, hdiv = compute_basic_metrics(
        min_dist[indices], region_id[indices], num_regions, normalize_entropy
    )

    return {
        "method": "random",
        "indices": indices,
        "avg_min_dist": avg_min_dist,
        "prox": prox,
        "Hdiv": hdiv,
    }


def run_ga_selection(
    n_samples,
    min_dist,
    region_id,
    num_regions,
    num_seeds,
    pop_size,
    num_gen,
    cross_rate,
    mut_rate,
    lambda1,
    lambda2,
    seed,
    normalize_entropy,
    elite_keep=1,
):
    """
    遗传算法选种：
        fitness(S) = lambda1 * Prox(S) + lambda2 * Hdiv(S)
    """
    rng = np.random.default_rng(seed)

    if num_seeds > n_samples:
        raise ValueError(f"num_seeds={num_seeds} 大于测试集样本数 {n_samples}")
    if num_seeds < 2:
        raise ValueError("GA 模式要求 num_seeds >= 2")

    def prox(ind):
        return float(1.0 / (np.mean(min_dist[ind]) + 1e-8))

    def hdiv(ind):
        return float(
            compute_entropy_from_regions(
                selected_regions=region_id[ind],
                num_regions=num_regions,
                normalize=normalize_entropy,
            )
        )

    def fitness(ind):
        return float(lambda1 * prox(ind) + lambda2 * hdiv(ind))

    def init_population():
        return [rng.choice(n_samples, size=num_seeds, replace=False).astype(np.int64)
                for _ in range(pop_size)]

    def tournament(pop, scores):
        i, j = rng.choice(len(pop), size=2, replace=False)
        return pop[i] if scores[i] > scores[j] else pop[j]

    def repair(child):
        unique = list(dict.fromkeys(int(x) for x in child))
        used = set(unique)
        while len(unique) < num_seeds:
            g = int(rng.integers(0, n_samples))
            if g not in used:
                unique.append(g)
                used.add(g)
        return np.asarray(unique[:num_seeds], dtype=np.int64)

    def crossover(p1, p2):
        if rng.random() > cross_rate:
            return p1.copy()
        cut = int(rng.integers(1, num_seeds))
        return repair(np.concatenate([p1[:cut], p2[cut:]]))

    def mutation(ind):
        ind = ind.copy()
        used = set(int(x) for x in ind)
        for i in range(num_seeds):
            if rng.random() < mut_rate:
                used.discard(int(ind[i]))
                g = int(rng.integers(0, n_samples))
                while g in used:
                    g = int(rng.integers(0, n_samples))
                ind[i] = g
                used.add(g)
        return ind.astype(np.int64)

    population = init_population()
    best_history, avg_history = [], []

    for gen in range(num_gen):
        scores = np.asarray([fitness(ind) for ind in population], dtype=np.float64)
        order = np.argsort(scores)[::-1]
        best_history.append(float(scores[order[0]]))
        avg_history.append(float(np.mean(scores)))

        new_pop = []
        keep = max(0, min(int(elite_keep), pop_size))
        for k in range(keep):
            new_pop.append(population[order[k]].copy())

        while len(new_pop) < pop_size:
            p1 = tournament(population, scores)
            p2 = tournament(population, scores)
            new_pop.append(mutation(crossover(p1, p2)))

        population = new_pop

        print(
            f"[GA] Gen {gen + 1:03d}/{num_gen}, "
            f"best={best_history[-1]:.6f}, avg={avg_history[-1]:.6f}"
        )

    scores = np.asarray([fitness(ind) for ind in population], dtype=np.float64)
    best_idx = int(np.argmax(scores))
    best = population[best_idx].astype(np.int64)

    avg_min_dist, prox_value, hdiv_value = compute_basic_metrics(
        min_dist[best], region_id[best], num_regions, normalize_entropy
    )

    return {
        "method": "ga",
        "indices": best,
        "avg_min_dist": avg_min_dist,
        "prox": prox_value,
        "Hdiv": hdiv_value,
        "best_fitness": float(scores[best_idx]),
        "best_history": np.asarray(best_history, dtype=np.float32),
        "avg_history": np.asarray(avg_history, dtype=np.float32),
    }


def save_seed_visuals(x_test, y_test, indices, out_dir, dataset, vis_num=20):
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_indices = indices[: min(vis_num, len(indices))]

    for i, idx in enumerate(vis_indices):
        x = x_test[idx]
        label = int(y_test[idx])

        plt.figure(figsize=(3, 3))
        if dataset in {"mnist", "fashion_mnist"}:
            img = x[..., 0] if x.ndim == 3 and x.shape[-1] == 1 else x
            plt.imshow(img, cmap="gray")
            plt.axis("off")
        else:
            plt.plot(x.reshape(-1))
            plt.xlabel("Time")
            plt.ylabel("Value")

        plt.title(f"idx={idx}, label={label}")
        plt.tight_layout()
        plt.savefig(out_dir / f"seed_{i:03d}_idx_{idx}_label_{label}.png", dpi=150)
        plt.close()


def run_exp2(args):
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)
    set_global_seed(args.random_seed)

    print("🚀 Exp2: Seed Selection")
    print(f"📌 dataset={args.dataset}, rnn_type={args.rnn_type}, mode={args.mode}")

    x_test, y_test = load_test_data(args)
    print(f"✅ 测试集加载完成: x_test={x_test.shape}, y_test={y_test.shape}")

    model = load_latest_model(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        model_dir=args.model_dir,
        model_path=args.model_path,
        compile_model=False,
    )

    boundary_data = load_latest_boundary(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        boundary_dir=args.boundary_dir,
        boundary_path=args.boundary_path,
    )
    boundaries = np.asarray(boundary_data["boundary"], dtype=np.float32)
    print(f"✅ 边界加载完成: boundary={boundaries.shape}")

    feature_start = time.perf_counter()
    print("🔍 提取测试集隐藏状态...")
    H_test = extract_hidden_states(
        model=model,
        x_batch=x_test,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
        verbose=0,
    )
    H_boundary = get_boundary_hidden_states(
        model=model,
        boundary_data=boundary_data,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
    )

    print(f"✅ H_test={H_test.shape}, H_boundary={H_boundary.shape}")

    print("📏 计算隐藏状态距离矩阵...")
    dist_matrix = hidden_distance_matrix(H_test, H_boundary)
    min_dist = dist_matrix.min(axis=1)
    region_id = dist_matrix.argmin(axis=1)
    num_regions = H_boundary.shape[0]
    feature_seconds = time.perf_counter() - feature_start

    global_avg, global_prox, global_hdiv = compute_basic_metrics(
        min_dist, region_id, num_regions, args.normalize_entropy
    )

    print(
        f"📊 全测试集: avg_min_dist={global_avg:.6f}, "
        f"prox={global_prox:.6f}, Hdiv={global_hdiv:.6f}"
    )

    algorithm_start = time.perf_counter()
    if args.mode == "random":
        result = run_random_selection(
            n_samples=len(x_test),
            min_dist=min_dist,
            region_id=region_id,
            num_regions=num_regions,
            num_seeds=args.num_seeds,
            seed=args.random_seed,
            normalize_entropy=args.normalize_entropy,
        )
    else:
        result = run_ga_selection(
            n_samples=len(x_test),
            min_dist=min_dist,
            region_id=region_id,
            num_regions=num_regions,
            num_seeds=args.num_seeds,
            pop_size=args.pop_size,
            num_gen=args.num_gen,
            cross_rate=args.cross_rate,
            mut_rate=args.mut_rate,
            lambda1=args.lambda1,
            lambda2=args.lambda2,
            seed=args.random_seed,
            normalize_entropy=args.normalize_entropy,
            elite_keep=args.elite_keep,
        )
    algorithm_seconds = time.perf_counter() - algorithm_start
    # Random needs only sampling; GA additionally needs hidden-state and
    # boundary-distance features to evaluate its fitness function.
    selection_seconds = algorithm_seconds + (feature_seconds if args.mode == "ga" else 0.0)

    indices = result["indices"]
    seeds = x_test[indices]
    labels = y_test[indices]
    selected_min_dist = min_dist[indices]
    selected_region_id = region_id[indices]

    pred = model.predict(seeds, batch_size=args.batch_size, verbose=0)
    pred_labels = np.argmax(pred, axis=1)
    seed_accuracy = float(np.mean(pred_labels == labels))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    meta = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "rnn_type": args.rnn_type,
        "mode": args.mode,
        "model_path": args.model_path,
        "boundary_path": args.boundary_path,
        "prepared_data_dir": args.prepared_data_dir,
        "num_test": int(len(x_test)),
        "num_seeds": int(args.num_seeds),
        "num_boundaries": int(len(boundaries)),
        "num_regions": int(num_regions),
        "normalize_entropy": bool(args.normalize_entropy),
        "random_seed": int(args.random_seed),
        "selection_seconds": float(selection_seconds),
        "selection_algorithm_seconds": float(algorithm_seconds),
        "selection_feature_seconds": float(feature_seconds if args.mode == "ga" else 0.0),
        "selection_time_scope": (
            "random sampling only" if args.mode == "random"
            else "hidden-state extraction, boundary-distance computation, and GA search"
        ),
        "global_test_metrics": {
            "avg_min_dist": global_avg,
            "prox": global_prox,
            "Hdiv": global_hdiv,
        },
        "selected_metrics": {
            "avg_min_dist": float(np.mean(selected_min_dist)),
            "prox": float(1.0 / (np.mean(selected_min_dist) + 1e-8)),
            "Hdiv": float(
                compute_entropy_from_regions(
                    selected_regions=selected_region_id,
                    num_regions=num_regions,
                    normalize=args.normalize_entropy,
                )
            ),
            "seed_accuracy": seed_accuracy,
        },
        "ga_params": {
            "pop_size": int(args.pop_size),
            "num_gen": int(args.num_gen),
            "cross_rate": float(args.cross_rate),
            "mut_rate": float(args.mut_rate),
            "lambda1": float(args.lambda1),
            "lambda2": float(args.lambda2),
            "elite_keep": int(args.elite_keep),
        },
    }

    if "best_fitness" in result:
        meta["selected_metrics"]["best_fitness"] = float(result["best_fitness"])

    return {
        "seeds": seeds.astype(np.float32),
        "labels": labels.astype(np.int64),
        "indices": indices.astype(np.int64),
        "min_dist": selected_min_dist.astype(np.float32),
        "region_id": selected_region_id.astype(np.int64),
        "meta": meta,
        "ga_best_history": result.get("best_history", None),
        "ga_avg_history": result.get("avg_history", None),
    }


def save_outputs(output, args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = output["meta"]
    timestamp = meta["timestamp"]
    dataset = meta["dataset"]
    rnn_type = meta["rnn_type"]
    mode = meta["mode"]

    seed_path = out_dir / make_seed_filename(dataset, rnn_type, mode, timestamp)
    metrics_json_path = out_dir / f"metrics_seeds_{dataset}_{rnn_type}_{mode}_{timestamp}.json"
    metrics_txt_path = out_dir / f"metrics_seeds_{dataset}_{rnn_type}_{mode}_{timestamp}.txt"

    meta_json = json.dumps(to_jsonable(meta), ensure_ascii=False, indent=2)

    save_dict = {
        "seeds": output["seeds"],
        "labels": output["labels"],
        "indices": output["indices"],
        "min_dist": output["min_dist"],
        "region_id": output["region_id"],
        "meta_json": np.array(meta_json),
    }
    if output["ga_best_history"] is not None:
        save_dict["ga_best_history"] = output["ga_best_history"]
    if output["ga_avg_history"] is not None:
        save_dict["ga_avg_history"] = output["ga_avg_history"]

    np.savez_compressed(seed_path, **save_dict)

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        f.write(meta_json)

    selected = meta["selected_metrics"]
    global_m = meta["global_test_metrics"]

    with open(metrics_txt_path, "w", encoding="utf-8") as f:
        f.write("Exp2 种子选择实验结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"数据集: {dataset}\n")
        f.write(f"模型类型: {rnn_type}\n")
        f.write(f"选择模式: {mode}\n")
        f.write(f"种子数量: {meta['num_seeds']}\n")
        f.write(f"边界实例数量: {meta['num_boundaries']}\n")
        f.write(f"随机种子: {meta['random_seed']}\n")
        f.write("\n[全测试集指标]\n")
        f.write(f"avg_min_dist: {global_m['avg_min_dist']:.6f}\n")
        f.write(f"prox: {global_m['prox']:.6f}\n")
        f.write(f"Hdiv: {global_m['Hdiv']:.6f}\n")
        f.write("\n[选中种子指标]\n")
        f.write(f"avg_min_dist: {selected['avg_min_dist']:.6f}\n")
        f.write(f"prox: {selected['prox']:.6f}\n")
        f.write(f"Hdiv: {selected['Hdiv']:.6f}\n")
        f.write(f"seed_accuracy: {selected['seed_accuracy']:.6f}\n")
        if "best_fitness" in selected:
            f.write(f"best_fitness: {selected['best_fitness']:.6f}\n")

    if args.save_vis:
        x_test, y_test = load_test_data(args)
        vis_dir = out_dir / f"seed_visuals_{dataset}_{rnn_type}_{mode}_{timestamp}"
        save_seed_visuals(x_test, y_test, output["indices"], vis_dir, dataset, args.vis_num)

    return seed_path, metrics_json_path, metrics_txt_path


def parse_args():
    parser = argparse.ArgumentParser(description="统一版 Exp2：种子选择实验")

    parser.add_argument("--dataset", type=str, required=True,
                        help="mnist / fashion_mnist / ecg5000")
    parser.add_argument("--rnn_type", type=str, required=True,
                        choices=["lstm", "gru", "simple_rnn", "bilstm", "cnn_lstm"])

    parser.add_argument("--model_dir", type=str, default="generated_boundaries")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--rnn_layer_name", type=str, default=None)

    parser.add_argument("--boundary_dir", type=str, default="generated_boundaries")
    parser.add_argument("--boundary_path", type=str, default=None)
    parser.add_argument("--prepared_data_dir", type=str, default="prepared_data")

    parser.add_argument("--mode", type=str, required=True, choices=["random", "ga"])
    parser.add_argument("--num_seeds", type=int, default=1000)
    parser.add_argument("--normalize_entropy", type=str2bool, default=True)

    parser.add_argument("--pop_size", type=int, default=40)
    parser.add_argument("--num_gen", type=int, default=30)
    parser.add_argument("--cross_rate", type=float, default=0.8)
    parser.add_argument("--mut_rate", type=float, default=0.05)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=0.5)
    parser.add_argument("--elite_keep", type=int, default=1)

    parser.add_argument("--out_dir", type=str, default="Exp2/Seeds")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--save_vis", type=str2bool, default=False)
    parser.add_argument("--vis_num", type=int, default=20)

    return parser.parse_args()


def main():
    args = parse_args()
    output = run_exp2(args)
    seed_path, metrics_json_path, metrics_txt_path = save_outputs(output, args)

    selected = output["meta"]["selected_metrics"]

    print("\n✅ Exp2 种子选择完成")
    print(f"💾 种子文件: {seed_path}")
    print(f"📄 指标 JSON: {metrics_json_path}")
    print(f"🧾 指标 TXT: {metrics_txt_path}")
    print("📊 选中种子指标:")
    print(f"   avg_min_dist = {selected['avg_min_dist']:.6f}")
    print(f"   prox         = {selected['prox']:.6f}")
    print(f"   Hdiv         = {selected['Hdiv']:.6f}")
    print(f"   seed_acc     = {selected['seed_accuracy']:.6f}")
    print(f"   selection_s  = {output['meta']['selection_seconds']:.6f}")


if __name__ == "__main__":
    main()
